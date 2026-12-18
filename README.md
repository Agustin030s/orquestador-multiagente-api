# Orquestador multi-agente como API de producción (FastAPI + Redis + Phoenix)

Pre-entrega 7 del curso AI Engineer. El sistema multi-agente de la Pre-entrega 6 es una **mesa de análisis de contratos** para *ConectaNet S.A.*, con un supervisor, un investigador, un analista, un sintetizador y un validador sobre LangGraph, Chroma y Voyage. Acá se expone como una **API REST asíncrona**:

- Las tareas se **encolan en Redis** y la API responde `202` al instante.
- Las ejecutan **workers**: tareas asyncio dentro de la API o un proceso aparte.
- El estado del grafo se guarda como **checkpoints en Redis**, así un job sobrevive a reinicios.
- Las acciones críticas **esperan aprobación humana** (HITL con `interrupt()`).
- Cada ejecución queda **trazada en Arize Phoenix**, con su costo y su latencia.

> ⚠️ **Todos los datos son FICTICIOS, con fines educativos**: ConectaNet, los 10 proveedores, los contratos, la inflación simulada y el tipo de cambio.
> La documentación detallada del núcleo multi-agente (topología, estado, guardrails y validación) está en [`docs/README_M6.md`](docs/README_M6.md).

**Contenido:**
1. [Qué hace (arquitectura y grafo)](#1-qué-hace)
2. [Ciclo de vida de un job](#2-ciclo-de-vida-de-un-job)
3. [Cómo levantar todo](#3-cómo-levantar-todo)
4. [Uso de la API](#4-uso-de-la-api)
5. [Prueba de 5 peticiones concurrentes](#5-prueba-de-5-peticiones-concurrentes)
6. [Observabilidad](#6-observabilidad)
7. [Decisiones de diseño](#7-decisiones-de-diseño)
8. [Resultados de la prueba de carga](#8-resultados-de-la-prueba-de-carga)
9. [Limitaciones y próximos pasos](#9-limitaciones-y-próximos-pasos)

[Tests](#tests) · [Estructura](#estructura) · [Variables de entorno](#variables-de-entorno)

---

## 1. Qué hace

### Arquitectura

```mermaid
flowchart LR
    C[Cliente<br/>curl / load_test.py] -- "POST /tasks (202)<br/>GET /tasks/{id}<br/>POST /tasks/{id}/approve" --> A[FastAPI<br/>app/main.py]
    A -- "LPUSH job_id" --> Q[(Redis<br/>queue:tasks)]
    A -- "HSET job:{id}" --> J[(Redis<br/>job:{id} · estado del job)]
    Q -- "BRPOP" --> W[Workers asyncio<br/>app/worker.py<br/>in-process o python -m app.worker]
    W -- "astream(thread_id = job_id)" --> G[Grafo LangGraph<br/>app/graph.py]
    G <-- "checkpoints<br/>(AsyncRedisSaver)" --> K[(Redis<br/>RedisJSON + RediSearch)]
    W -- "RUNNING → AWAITING_APPROVAL<br/>→ DONE / FAILED / REJECTED" --> J
    G -- "solo tras aprobación" --> O[(Redis<br/>outbox:renegociaciones)]
    G -- "Claude (Sonnet / Haiku)" --> L[Anthropic API]
    G -- "búsqueda semántica" --> V[(Chroma + Voyage)]
    W -. "spans OTLP" .-> P[Arize Phoenix<br/>:6006]
    G -. "spans OpenInference" .-> P
```

- **La API nunca ejecuta el grafo.** Valida la entrada, crea el job y lo encola.
- **Los workers ejecutan.** Usan `thread_id = job_id`, así que cada job es un hilo persistido en Redis.
- **Todo es `async`.** Redis se usa con `redis.asyncio` y las herramientas bloqueantes corren con `asyncio.to_thread`.

### El grafo, con los nodos nuevos de costo y HITL

Diagrama generado con `python scripts/export_graph.py`. El texto está en [`docs/graph_api.mmd`](docs/graph_api.mmd). Las líneas punteadas son aristas condicionales.

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	estimar_costo(estimar_costo)
	supervisor(supervisor)
	investigador(investigador)
	analista(analista)
	sintetizador(sintetizador)
	validador(validador)
	proponer_accion(proponer_accion)
	aprobacion_humana(aprobacion_humana)
	ejecutar_accion(ejecutar_accion)
	__end__([<p>__end__</p>]):::last
	__start__ --> estimar_costo;
	analista --> supervisor;
	aprobacion_humana -.-> __end__;
	aprobacion_humana -.-> ejecutar_accion;
	aprobacion_humana -.-> supervisor;
	estimar_costo -.-> aprobacion_humana;
	estimar_costo -.-> supervisor;
	investigador --> supervisor;
	proponer_accion -.-> __end__;
	proponer_accion -.-> aprobacion_humana;
	sintetizador --> supervisor;
	supervisor -.-> analista;
	supervisor -.-> investigador;
	supervisor -.-> proponer_accion;
	supervisor -.-> sintetizador;
	supervisor -.-> validador;
	validador --> supervisor;
	ejecutar_accion --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Nodo | Qué hace |
|---|---|
| `estimar_costo` | Estima el costo **antes** de ejecutar a los especialistas, sin usar LLM. Si supera `HITL_COST_THRESHOLD_USD`, el job pausa en la fase "presupuesto". |
| `supervisor` … `validador` | El orquestador del M6, **sin cambios**. |
| `proponer_accion` | Siempre se pasa por acá después de `FINALIZAR`, así que el supervisor no puede saltearlo. Si el usuario **pidió** una acción ("registrá una solicitud de renegociación"), la arma **a partir del análisis**: el contrato #1 del ranking y su costo adicional. |
| `aprobacion_humana` | Llama a `interrupt({...})` con la acción propuesta, el motivo de la criticidad, el costo estimado, un resumen y los datos. Se reanuda con `Command(resume=decisión)`. |
| `ejecutar_accion` | Solo se llega desde una aprobación positiva. Ejecuta `registrar_solicitud_renegociacion`, que escribe en el outbox `outbox:renegociaciones`. Ningún agente tiene esa herramienta. |

**Reglas de criticidad** (`is_critical(state) -> (bool, motivo)` en [`app/hitl.py`](app/hitl.py)). Son deterministas y no usan LLM:

1. **Acción con efectos secundarios.** El plan incluye registrar una solicitud de renegociación ante el proveedor.
2. **Costo estimado.** Supera `HITL_COST_THRESHOLD_USD` (0,05 por defecto).
   - Se estima por perfil, según haya cálculos o no, y por alcance, según cuántos contratos se nombran.
   - El perfil de cálculo está calibrado con la corrida real del M6 ([`docs/ejemplo_traza.json`](docs/ejemplo_traza.json): 20k + 124k tokens, unos USD 0,10).
3. **Monto involucrado.** El ahorro de la acción, o el mayor costo adicional por ajuste del análisis, supera `HITL_AMOUNT_THRESHOLD_ARS`.
   - Los montos en USD se convierten con `TIPO_CAMBIO_ARS_POR_USD`, un tipo de cambio ficticio.

## 2. Ciclo de vida de un job

```mermaid
stateDiagram-v2
    [*] --> PENDING: POST /tasks (202)
    PENDING --> RUNNING: un worker lo toma (BRPOP + lease)
    RUNNING --> AWAITING_APPROVAL: interrupt() del HITL
    AWAITING_APPROVAL --> RUNNING: POST /approve (aprobado o rechazado)
    RUNNING --> RUNNING: recuperación tras un reinicio
    RUNNING --> DONE: el grafo terminó
    RUNNING --> REJECTED: un humano rechazó
    RUNNING --> FAILED: cualquier excepción o timeout
    PENDING --> FAILED
    AWAITING_APPROVAL --> FAILED
    DONE --> [*]
    FAILED --> [*]
    REJECTED --> [*]
```

- **Las transiciones se validan en código** (`TRANSICIONES` en [`app/schemas.py`](app/schemas.py)). Por ejemplo, aprobar un job DONE devuelve `409`.
- **Cada escritura es atómica.** Se hace con `WATCH` + `MULTI/EXEC`: si dos workers, o dos `/approve`, tocan el mismo job, uno gana y el otro reintenta o recibe `409`.
- **El job vive en el hash `job:{id}`.** Tiene un TTL de `JOB_TTL_SECONDS` (7 días). Campos:
  - `status`, `query`, `created_at`, `started_at`, `finished_at` (en UTC);
  - `result`, y `error` con tipo y mensaje;
  - `pending_approval`, y `approval` con decisión, aprobador, comentario y fecha;
  - `usage`, con los tokens por modelo y el costo estimado;
  - `trace_id` y `attempts`.
- **Un job puede pausar dos veces**: una por presupuesto al principio y otra por la acción o el monto al final.
- **`attempts` cuenta los tramos de ejecución.** Un job con una pausa termina con 2.

## 3. Cómo levantar todo

**Requisitos:**
- Docker Desktop.
- Python 3.12 para el modo sin Docker (también probado con 3.13).
- El `.env` con `ANTHROPIC_API_KEY`, `VOYAGE_API_KEY` y `APPROVAL_API_KEY`. Copiá [`.env.example`](.env.example).
- La base vectorial `chroma_db/` ya indexada: se reutiliza la del M6 y no se reindexa. Si no la tenés, corré `python scripts/ingest.py`.

### a) Todo con Docker Compose

```bash
cp .env.example .env              # Windows: copy .env.example .env  → y completá las keys
docker compose up -d --build      # redis + phoenix + api
docker compose --profile worker up -d --build   # (opcional) + worker en un proceso aparte
```

Verificá cada servicio:

| Servicio | Cómo verificarlo | Qué esperar |
|---|---|---|
| Redis | `docker compose exec redis redis-cli ping` | `PONG` |
| Módulos de Redis | `docker compose exec redis redis-cli MODULE LIST` | aparecen `search` y `ReJSON` (los necesita `AsyncRedisSaver`) |
| API | `curl http://localhost:8000/health` | `"status": "ok"`, `"workers_activos": 3` |
| Swagger | http://localhost:8000/docs | los 5 endpoints, con ejemplos |
| Phoenix | http://localhost:6006 | la UI; el proyecto `orquestador-api` aparece con la primera traza |
| Logs | `docker compose logs -f api` (o `worker`) | `3 worker(s) iniciados`, `Trazas -> Phoenix ...` |

> Si `MODULE LIST` no muestra `search` ni `ReJSON`, cambiá la imagen de Redis por `redis/redis-stack-server:latest`. Está comentada en [`docker-compose.yml`](docker-compose.yml).

> **Problemas comunes:**
> - *La API sale con `No se pudo conectar a Redis`* y `docker compose ps` muestra Redis sin el puerto publicado: otro Redis ya ocupa el 6379 de tu PC. Detenelo (`docker stop <nombre>`) o poné `REDIS_HOST_PORT=6380` en el `.env`, y recreá con `docker compose up -d --force-recreate redis api`.
> - *Phoenix pide email y contraseña:* desde la versión 21 arranca con login. El compose lo desactiva (`PHOENIX_ENABLE_AUTH=false`) porque, con login, también rechaza las trazas sin API key. Si lo activás, el usuario inicial es `admin@localhost` / `admin`.

### b) Sin Docker para la API (Redis y Phoenix en Docker, la API con uvicorn local)

**Windows (PowerShell):**
```powershell
docker compose up -d redis phoenix
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env            # y completá las keys
uvicorn app.main:app --reload
```

**macOS / Linux:**
```bash
docker compose up -d redis phoenix
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # y completá las keys
uvicorn app.main:app --reload
```

**Worker como proceso aparte.** Es opcional y usa la misma lógica: en otra terminal, con el venv activado, corré `python -m app.worker`. Para que **solo** trabajen los workers externos, poné `WORKER_CONCURRENCY=0` en la API.

### Variables de entorno

| Variable | Default | Para qué |
|---|---|---|
| `ANTHROPIC_API_KEY` | (obligatoria) | LLM principal |
| `SUPERVISOR_MODEL` / `SPECIALIST_MODEL` | `claude-sonnet-5-5` / `claude-haiku-5-5` | Sonnet: supervisor y sintetizador. Haiku: especialistas y juez. Se configuran en [`config.py`](config.py) y [`llm.py`](llm.py). |
| `VOYAGE_API_KEY`, `EMBEDDING_MODEL` | (obligatoria), `voyage-4` | Embeddings; siempre Voyage |
| `REDIS_URL` | `redis://localhost:6379/0` | Cola, jobs, checkpoints y outbox |
| `JOB_TTL_SECONDS` | `604800` (7 días) | TTL del job **y** de sus checkpoints |
| `WORKER_CONCURRENCY` | `3` | Workers asyncio dentro de la API (`0` = solo externos) |
| `JOB_TIMEOUT_SECONDS` | `300` | Tope de cada tramo. Una consulta amplia del M6 tardó 160 s sola; con 5 concurrentes, 180 s queda justo. |
| `SHUTDOWN_GRACE_SECONDS` | `10` | Al apagar, cuánto se espera a los jobs en curso |
| `APPROVAL_API_KEY` | (obligatoria para `/approve`) | Header `X-Approval-Key`. Sin ella, `/approve` responde 503. |
| `HITL_COST_THRESHOLD_USD` | `0.05` | Regla 2 |
| `HITL_AMOUNT_THRESHOLD_ARS` | `1000000` | Regla 3 |
| `TIPO_CAMBIO_ARS_POR_USD` | `1000` (ficticio) | Compara montos en USD contra el umbral en ARS |
| `OBSERVABILITY_BACKEND` | `phoenix` | `phoenix`, `langsmith` o `none` |
| `PHOENIX_COLLECTOR_ENDPOINT` | `http://localhost:6006` | Collector OTLP sobre HTTP (`/v1/traces`) |
| `PHOENIX_PROJECT_NAME` | `orquestador-api` | Proyecto en Phoenix |
| `PHOENIX_INSTRUMENT_ANTHROPIC_SDK` | `false` | Ver la [sección 6](#6-observabilidad): duplica el costo |
| `LANGSMITH_API_KEY` | — | Solo si `OBSERVABILITY_BACKEND=langsmith` |
| `TAVILY_API_KEY` | — | Inflación real (opcional; sin ella se usa una fuente simulada) |
| `MAX_STEPS`, `MAX_REVISIONS`, `RECURSION_LIMIT`, `MIN_*_SCORE` | 12, 2, 25, 3/4 | Límites del orquestador del M6 |

## 4. Uso de la API

| Método y ruta | Qué hace | Códigos |
|---|---|---|
| `POST /tasks` | Valida, crea el job en PENDING, lo encola y responde **sin esperar al agente**. Acepta el header `Idempotency-Key`. | 202, 422 |
| `GET /tasks/{job_id}` | Estado actual, con `pending_approval` si espera y `result` o `error` al terminar | 200, 404 |
| `GET /tasks?status=AWAITING_APPROVAL` | Lista filtrada: la bandeja de aprobación | 200 |
| `POST /tasks/{job_id}/approve` | Registra `{approved, comment, approver}` y reencola el job. Exige el header `X-Approval-Key`. | 200, 401, 404, 409, 503 |
| `GET /health` | Redis, checkpointer, Phoenix y workers activos | 200, 503 |

Todos los errores tienen la misma forma, por ejemplo `{"error": "conflict", "detail": "El job ... está en DONE: no puede pasar a RUNNING."}`. Nunca se devuelve un traceback.

### Con curl (macOS / Linux / Git Bash)

```bash
# 1) Crear una tarea
curl -s -X POST http://localhost:8000/tasks -H "Content-Type: application/json" \
  -H "Idempotency-Key: pedido-001" \
  -d '{"query": "Calculá cuánto costará el contrato con PantallaSur en 12 meses y registrá una solicitud de renegociación de su cláusula de ajuste."}'
# → 202 {"job_id": "3f67...", "status": "PENDING", "status_url": "/tasks/3f67...", "idempotent_replay": false}

# 2) Consultar el estado (polling)
curl -s http://localhost:8000/tasks/3f67...

# 3) Bandeja de aprobación
curl -s "http://localhost:8000/tasks?status=AWAITING_APPROVAL"

# 4) Aprobar (o rechazar con "approved": false)
curl -s -X POST http://localhost:8000/tasks/3f67.../approve -H "Content-Type: application/json" \
  -H "X-Approval-Key: $APPROVAL_API_KEY" \
  -d '{"approved": true, "comment": "OK, enviar la solicitud.", "approver": "compras@conectanet"}'
```

### Con PowerShell (Windows)

```powershell
$api = "http://localhost:8000"
$cuerpo = @{ query = "¿Cuánto costará el contrato con StreamVista en los próximos 12 meses con la inflación actual?" } | ConvertTo-Json
$job = Invoke-RestMethod -Method Post -Uri "$api/tasks" -ContentType "application/json; charset=utf-8" -Body $cuerpo
Invoke-RestMethod "$api/tasks/$($job.job_id)"                        # estado
Invoke-RestMethod "$api/tasks?status=AWAITING_APPROVAL"              # bandeja
$decision = @{ approved = $true; comment = "OK"; approver = "compras@conectanet" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$api/tasks/$($job.job_id)/approve" -ContentType "application/json" `
  -Headers @{ "X-Approval-Key" = "cambia-esto" } -Body $decision
```

> En PowerShell, `curl` es un alias de `Invoke-WebRequest`. Para usar la sintaxis de curl, escribí `curl.exe`.

### Un job pausado sobrevive a un reinicio de la API

El estado del grafo vive en Redis (`AsyncRedisSaver`, `thread_id = job_id`), no en la memoria del proceso. Para comprobarlo:

1. Creá la tarea de PantallaSur del ejemplo y esperá a que quede en `AWAITING_APPROVAL`.
2. Reiniciá la API: `docker compose restart api`, o `Ctrl+C` y `uvicorn app.main:app` de nuevo.
3. Aprobala con `POST /tasks/{id}/approve`.

El job termina en DONE **sin volver a ejecutar a los agentes**: retoma desde el nodo `aprobacion_humana`, ejecuta la acción y el outbox tiene la solicitud (`docker compose exec redis redis-cli LRANGE outbox:renegociaciones 0 -1`). El test `test_job_pausado_se_retoma_desde_otro_proceso` verifica lo mismo con un grafo recién compilado.

## 5. Prueba de 5 peticiones concurrentes

[`scripts/load_test.py`](scripts/load_test.py) hace lo siguiente:

- **Envía 5 consultas distintas a la vez** con `httpx.AsyncClient` y `asyncio.gather`. La 4 dispara el HITL por costo (regla 2) y la 5 por acción (regla 1); la 3 puede dispararlo por monto (regla 3).
- **Hace polling con backoff** hasta que cada job termina o queda esperando aprobación.
- **Mide que la API no se bloquee**: consulta `GET /health` cada 2 s mientras corren los jobs y registra su latencia.

**Paso a paso:**

1. Levantá todo (sección 3) y verificá `curl http://localhost:8000/health`.
2. Corré la prueba con el venv activado: `python scripts/load_test.py --auto-approve`.
   - `--auto-approve` aprueba solo los jobs en espera.
   - Sin el flag, la prueba se detiene en `AWAITING_APPROVAL` e imprime los `curl` para aprobar a mano.
3. El reporte sale por consola y en `results/load_test_<timestamp>.json`:
   - **por job**: estado, latencia total, tiempo esperando aprobación, latencia sin esa espera, tokens y costo;
   - **agregados**: p50 y p95, con y sin la aprobación humana; costo total y promedio por ejecución; latencia de `/health` durante la carga.
4. Al final imprime el **proyecto de Phoenix** y el **rango horario** de la corrida, en UTC y en hora local.

**Cómo leerlo en Phoenix** (http://localhost:6006 → proyecto `orquestador-api`):

- **Filtrá por el rango horario** que imprimió el script (selector de tiempo arriba a la derecha).
- **Costo por ejecución.** En la pestaña *Traces* activá la columna *Cost*. Cada `job.run` muestra el costo de su tramo, que es la suma de sus spans LLM. En *Sessions*, el costo total del job suma la pausa y la reanudación, porque comparten `session.id`.
- **Latencia p95.** El encabezado del proyecto muestra percentiles de latencia (según la versión, P50 y P99) y *Dashboards* muestra la distribución. El p95 exacto de las 5 ejecuciones es el que calcula el script, ya que Phoenix no permite elegir cualquier percentil en todas las versiones.
- **Contraste de costos.** El costo de Phoenix tiene que coincidir con `usage.costo_estimado_usd` del job. Si no coincide, revisá el doble conteo y la carga de precios de la sección 6.

Qué capturas tomar y dónde: [`screenshots/README.md`](screenshots/README.md).

**Cómo provocar un job FAILED** (captura 06):

1. En el `.env` poné `JOB_TIMEOUT_SECONDS=5`, y corré `docker compose up -d --force-recreate api` (o reiniciá uvicorn).
2. Creá una tarea; cualquiera tarda más de 5 s:
   ```powershell
   Invoke-RestMethod -Method Post -Uri http://localhost:8000/tasks -ContentType "application/json" -Body '{"query":"¿Qué contratos tienen un tope en el ajuste de precio?"}'
   ```
3. A los pocos segundos, `GET /tasks/{id}` devuelve `"status": "FAILED"` con `error.tipo = "TimeoutError"`, y en Phoenix su `job.run` aparece en ERROR.
4. Volvé a poner `JOB_TIMEOUT_SECONDS=300` y recreá la API de nuevo.

## 6. Observabilidad

[`app/observability.py`](app/observability.py) inicializa todo una vez, en el lifespan. **Si Phoenix no está, la API arranca igual**: avisa en el log y en `/health` muestra `observabilidad.ok = false`.

| Qué | Cómo |
|---|---|
| Cada nodo del grafo, cada llamada al LLM (modelo y tokens) y cada herramienta | `phoenix.otel.register(..., batch=True)` + `LangChainInstrumentor` de OpenInference |
| Una traza por tramo de ejecución | Span raíz propio `job.run`, con `session.id = job_id` y metadatos (job, intento, si hubo HITL, worker) |
| Pausa y reanudación del HITL | Eventos `hitl.pausa` y `hitl.reanudacion` en `job.run`, y spans `hitl.is_critical` y `hitl.ejecutar_accion` |
| Funciones que la librería no ve | Spans propios: `worker.preparar_entrada`, `worker.recuperar_jobs`, `job_store.*` (solo dentro de una traza, para no llenar Phoenix de trazas sueltas del polling) |
| Errores | El `job.run` de un job FAILED queda en **ERROR**, con la excepción registrada |
| `trace_id` | Se guarda en el `JobRecord`, así el job se cruza con su traza |

**Cómo encontrar las trazas de un job:** en *Sessions*, buscá el `job_id`, o en *Traces* filtrá con `session.id == "<job_id>"`.

**Costo en Phoenix.** Phoenix calcula el costo de cada span LLM con `llm.model_name` y `llm.token_count.prompt/completion`, que agrega el instrumentor, y lo suma por traza y por sesión. Su tabla de precios incorporada viene de LiteLLM y se actualiza sola. **Revisá en *Settings → Models* si ya incluye `claude-sonnet-5-5` y `claude-haiku-5-5`**. Si no los incluye, el costo sale vacío y hay que cargarlos **antes** de la corrida, porque Phoenix no recalcula trazas viejas:

*Settings → Models → Add new model*:

| Model Name | Name Pattern (regex) | Provider | Prompt (Input) Cost / 1M | Completion (Output) Cost / 1M |
|---|---|---|---|---|
| Claude Sonnet 5.5 | `claude-sonnet-5-5.*` | anthropic | 2.00 | 10.00 |
| Claude Haiku 5.5 | `claude-haiku-5-5.*` | anthropic | 0.10 | 0.50 |

Precios en USD por millón de tokens, [verificados en la documentación oficial de Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) el 18/12/2026. Haiku 5.5 cobra USD 0,50 / 2,50 en prompts de más de 100k tokens; los de este sistema están muy por debajo. La misma tabla está en `PRECIOS_USD_POR_MTOK` y se usa para el **costo propio** de cada job (`JobRecord.usage`), que sirve de contraste.

> **Por qué `PHOENIX_INSTRUMENT_ANTHROPIC_SDK=false` por defecto.** `ChatAnthropic` usa el SDK de Anthropic por dentro. Con los dos instrumentors activos, cada llamada queda **dos veces** como span LLM con tokens (el de LangChain y el del SDK), y Phoenix **duplica el costo** de la traza. El span de LangChain ya mide la llamada de red: modelo, tokens y latencia. Activalo solo si querés ver la petición HTTP cruda, sabiendo que el costo sale el doble.

> **Dos fuentes más de spans que hubo que domar (descubiertas en la primera corrida real):**
> - **El SDK de Anthropic (≥ 2.2x) trae instrumentación OpenTelemetry propia, encendida por defecto.** Con un `TracerProvider` global, cada llamada salía también como span `anthropic.messages.create` con tokens, y Phoenix mostraba **el doble** de tokens y de costo que `JobRecord.usage`. `init_observability` fija `ANTHROPIC_OPEN_TELEMETRY=false` antes de crear los clientes (si lo definís en el `.env`, manda el tuyo).
> - **FastAPI (≥ 0.16x) traza cada petición HTTP por su cuenta.** El polling de la prueba de carga generaba cientos de trazas sueltas `GET /tasks/{job_id}` y `GET /health`. Se excluyen los `GET` con `FastAPI(telemetry={"exclude": ...})`, y se conservan las de `POST /tasks` y `POST /approve`.

**LangSmith (opcional).** Con `OBSERVABILITY_BACKEND=langsmith` y `LANGSMITH_API_KEY`, LangChain y LangGraph envían las trazas solos (`LANGSMITH_TRACING=true` y `LANGSMITH_PROJECT`). Los spans propios de OpenTelemetry quedan sin enviar.

## 7. Decisiones de diseño

| Decisión | Por qué |
|---|---|
| **Cola en Redis y no `BackgroundTasks`** | `BackgroundTasks` corre en el mismo proceso, después de la respuesta: si la API se reinicia, la tarea se pierde, no hay reintentos, no se puede repartir entre procesos y no hay estado consultable. Con la lista `queue:tasks` y `BRPOP`, el trabajo sobrevive en Redis, cualquier worker lo toma y el estado está en `job:{id}`. |
| **Workers in-process y también en un proceso aparte** | In-process (el default) es un solo contenedor, simple para desarrollar. `python -m app.worker` permite escalar API y workers por separado, por ejemplo `--scale worker=3`, sin tocar el código: los dos usan `WorkerPool` y `procesar_job`. |
| **`AsyncRedisSaver`** | Es el checkpointer oficial de LangGraph para Redis. Se crea **una vez** en el lifespan (con `asetup()`) y se comparte. El TTL de los checkpoints es el mismo que el del job, con `refresh_on_read`. **Un detalle no obvio:** su serializador JSON, por seguridad, no reconstruye clases desconocidas, y nuestros `ResearchFinding` volverían como `dict` al reanudar. Por eso se registran explícitamente (`allowed_json_modules`) y hay un test de ida y vuelta. |
| **Todo async** | Un `redis.Redis` síncrono, un `requests` o un `time.sleep` dentro de un `async def` congelan el event loop y frenan **todas** las peticiones y los workers in-process. Chroma, Voyage, la lectura de archivos y Tavily son bloqueantes: las herramientas del investigador corren con `asyncio.to_thread` (`con_version_async` en `tools/common.py`), y el índice y Chroma se precargan en un hilo al arrancar. |
| **El FAILED está garantizado** | Cada tramo corre dentro de `asyncio.timeout(JOB_TIMEOUT_SECONDS)` y de un `try/except` que pasa a FAILED **cualquier** excepción: del LLM, de Redis, de Chroma, `GraphRecursionError` o timeout. El error se guarda con tipo y mensaje, sin traceback ni secretos, y el span queda en ERROR. Un `procesar_job` externo es la última red de seguridad. El cliente nunca queda haciendo polling infinito. |
| **Recuperación** | Al arrancar se reencolan los jobs RUNNING que nadie tiene tomados. Cada worker toma un *lease* (`SET lock:job:{id} NX EX`) para que el mismo job no corra dos veces. El worker decide desde dónde seguir **mirando el checkpoint**: nuevo, reanudar con la aprobación, o continuar tras una caída sin repetir los nodos ya terminados. |
| **Reglas de criticidad en código** | La pausa no puede depender de que un LLM "se acuerde" de pedir permiso. `FINALIZAR` pasa siempre por `proponer_accion`, y `ejecutar_accion` solo es alcanzable desde una aprobación positiva; además verifica la aprobación otra vez (defensa en profundidad). La acción se arma con el **análisis** (resultados de herramientas), no con texto libre del LLM. |
| **Por qué el HITL necesita checkpointer** | `interrupt()` corta la ejecución y la pausa puede durar horas. Sin un checkpointer persistente, el estado (hallazgos, cálculos, respuesta) se perdería con cualquier reinicio. Con Redis, cualquier worker lo retoma con `Command(resume=...)`. |
| **Seguridad de `/approve`** | Usa el header `X-Approval-Key`, comparado con `secrets.compare_digest` (tiempo constante). Si no está configurada, responde 503: nunca queda abierta por olvido. La transición `AWAITING_APPROVAL → RUNNING` es atómica, así que dos aprobaciones simultáneas no reanudan dos veces. Cada decisión queda auditada: quién, cuándo, comentario y fase. |
| **Idempotencia** | En la API, `Idempotency-Key` (`SET idem:{key} NX`): un cliente que reintenta recibe el mismo job. En la acción, una clave por job y contrato evita registrar dos solicitudes si el worker se cae justo después de escribir el outbox. |

## 8. Resultados de la prueba de carga

<!-- RESULTADOS_CARGA -->

Corrida real del 18/12/2026, de 15:08:59 a 15:12:55 (hora local; 18:08–18:12 UTC), con `python scripts/load_test.py --auto-approve`. Se usaron `claude-sonnet-5-5`, `claude-haiku-5-5` y `voyage-4`, con Docker Compose (redis:8, Phoenix v23 y la API con 3 workers in-process). Las 5 peticiones se enviaron a la vez. Archivo: `results/load_test_20261218_151255.json` (no se versiona).

| # | Consulta | Estado final | HITL (regla) | Latencia total (s) | Espera de aprobación (s) | Costo (USD) | Costo previo estimado (USD) |
|---|---|---|---|---|---|---|---|
| 1 | Penalidad por rescisión de CineNova | DONE | — | 25,56 | 0 | 0,0229 | 0,0156 |
| 2 | Contratos con tope en el ajuste | DONE | — | 40,63 | 0 | 0,0386 | 0,0390 |
| 3 | Costo de StreamVista a 12 meses | DONE | final: regla 3 (ARS 8,7 M de costo adicional de CN-2026-001) | 63,26 | 2,07 | 0,0486 | 0,0420 |
| 4 | Ajuste por inflación, costo y prioridad (todos) | DONE | presupuesto: regla 2 (USD 0,1049 > 0,05) + final: regla 3 (ARS 132 M) | 236,08 | 4,08 | 0,1391 | 0,1049 |
| 5 | PantallaSur + solicitud de renegociación | DONE | final: reglas 1 y 3 (acción sobre CN-2026-003) | 138,44 | 2,07 | 0,0860 | 0,0420 |

| Métrica | Valor |
|---|---|
| Latencia p50 / p95 (con aprobación humana) | 63,26 s / 216,55 s |
| Latencia p50 / p95 (sin aprobación humana) | 61,19 s / 212,87 s |
| Costo total / promedio por ejecución | USD 0,3351 / USD 0,0670 |
| Latencia de `/health` durante la carga (p50 / p95 / máx.) | 16,2 ms / 23,7 ms / 1.130 ms (116 muestras, 0 errores) |
| Costo según Phoenix (suma de las 5 sesiones) | **USD 0,3351**: coincide con el costo propio, job por job y en tokens |

**Lectura de los resultados:**

- **La API no se bloqueó.** Mientras corrían 5 ejecuciones de varios minutos, `/health` respondió siempre, con un p95 de 24 ms. Hubo un único pico de 1,1 s entre 116 muestras: fue un instante de competencia por CPU en el contenedor (Chroma y la serialización de checkpoints corren en la misma máquina), sin errores. `POST /tasks` devolvió 202 al instante.
- **El HITL se disparó donde correspondía.**
  - La consulta 4 pausó **dos veces**: antes de gastar, por presupuesto, y al final, por monto.
  - La 5 pausó por la acción pedida. Es la única que ejecutó una acción y escribió **una** solicitud (CN-2026-003, PantallaSur) en `outbox:renegociaciones`.
  - La 3 pausó por la regla 3 sin acción. Se aprueba la entrega de un análisis con un monto alto, pero no se ejecuta nada.
- **Los `attempts` coinciden con las pausas.** La consulta 4 tiene 3 tramos y las 3 y 5 tienen 2 cada una. En Phoenix, cada job es una **sesión** con ese mismo número de trazas.
- **El p95 lo domina la consulta 4.** Es la amplia: 10 contratos y 6 proyecciones, con unos 180k tokens de entrada. Por eso `JOB_TIMEOUT_SECONDS` es 300 y no 180: con 180, su primer tramo habría quedado muy cerca del límite.
- **El costo de Phoenix es confiable.** En la primera corrida (14:39) Phoenix mostraba el doble, porque el SDK de Anthropic y FastAPI emitían spans propios (ver la sección 6). Corregido eso, los tokens y el costo de cada sesión coinciden con `JobRecord.usage`.
- **Un FAILED real** (captura `06_job_failed.png`). Al provocar la falla por timeout, la cuenta de Anthropic ya no tenía crédito, y el job falló antes, por un error real del proveedor: `AnthropicInvalidRequestError` (400, saldo insuficiente). Terminó en FAILED en 0,7 s, con el tipo y el mensaje en `error`, sin traceback ni claves. El span `job.run` quedó en ERROR, con la excepción propagada por `orquestador` → `supervisor` → `ChatAnthropic`, y el job no quedó trabado en RUNNING.
- **La estimación previa de costo** acertó el orden de magnitud y siempre separó a la consulta cara (la 4) de las baratas. Subestimó la 5 a la mitad: el analista y el sintetizador trabajaron más de lo que prevé el perfil calibrado.

## 9. Limitaciones y próximos pasos

- **Cola.** La lista de Redis con `BRPOP` no tiene reintentos automáticos con backoff, ni *dead-letter queue*, ni prioridades: si un worker muere a mitad de un job, ese job solo se recupera al reiniciar. El paso siguiente sería **Arq** (async y nativo de Redis) o **Celery**, o Redis Streams con grupos de consumidores y `XAUTOCLAIM`.
- **Autenticación.** Hay una única clave compartida para aprobar y la creación de tareas es abierta. Falta autenticación real (OAuth2/JWT con roles: quién puede crear y quién aprobar) y que el `approver` salga del token, no del body.
- **Rate limiting.** No hay límite por cliente. Con 5 concurrentes alcanza, pero a escala hace falta uno por IP o por usuario, y controlar el *rate limit* de Anthropic (429) con una cola de prioridad o un semáforo global.
- **Escalado horizontal.** Las réplicas de la API y los workers ya comparten Redis. Faltan un *healthcheck* propio del worker, métricas (largo de la cola, jobs por estado) para autoescalar, y mover Chroma a un servidor (`chroma run` o un servicio gestionado): hoy es un directorio montado en cada contenedor.
- **Estimación de costo.** Es una heurística calibrada con **una** corrida real. Mejoraría con un histórico de costos por tipo de consulta, por ejemplo una regresión sobre `JobRecord.usage`.
- **Outbox.** Solo se escribe: no hay un proceso que "envíe" las solicitudes ni que confirme su entrega.
- **Cancelación.** No hay un endpoint para cancelar un job en curso (`DELETE /tasks/{id}`).

---

## Tests

Usan `unittest`, **sin API keys ni Redis real**: fakeredis async en lugar de Redis, `MemorySaver` en lugar de `AsyncRedisSaver` y LLMs simulados.

```bash
python -m unittest discover tests
```

| Archivo | Qué verifica |
|---|---|
| `tests/test_api.py` | `POST /tasks` responde 202 al instante aunque el grafo tarde 30 s; 404, 401 (sin clave o clave incorrecta), 409, 422; `Idempotency-Key`; `/health`; el flujo HITL completo por HTTP |
| `tests/test_worker.py` | DONE; FAILED por excepción en un nodo; FAILED por timeout; acción aprobada que se ejecuta en el outbox; acción rechazada que termina REJECTED sin ejecutarse; pausa por presupuesto antes de los especialistas; job pausado retomado por un grafo nuevo; recuperación de huérfanos |
| `tests/test_hitl.py` | `is_critical` con cada regla; estimación de costo; propuesta de acción; outbox idempotente; serialización de checkpoints con la allowlist |
| `tests/test_job_store.py` | Transiciones válidas e inválidas, atomicidad (dos `/approve` simultáneos), TTL, listado, locks |
| `tests/test_graph.py`, `test_state.py`, `test_validation.py`, `test_analysis_tools.py`, `test_inflacion.py` | Los tests del M6, sin cambios |

## Estructura

```
orquestador-multiagente-api/
├── app/
│   ├── main.py            # FastAPI: endpoints, lifespan, arranque de workers, errores uniformes
│   ├── graph.py           # grafo del M6 + estimar_costo + HITL, con AsyncRedisSaver
│   ├── worker.py          # consume la cola, ejecuta el grafo, actualiza el job (python -m app.worker)
│   ├── hitl.py            # is_critical, nodos de aprobación y acción, herramienta del outbox, /approve
│   ├── observability.py   # Phoenix / LangSmith, spans propios, precios y costo propio
│   ├── schemas.py         # requests, responses, JobRecord y transiciones de estado
│   └── job_store.py       # Redis async: hash job:{id}, índices por estado, cola, locks
├── agents/ tools/ state.py graph.py llm.py vectorstore.py config.py main.py   # núcleo del M6
├── scripts/load_test.py   # 5 peticiones concurrentes + reporte
├── scripts/export_graph.py, ingest.py, generate_contracts.py
├── screenshots/README.md  # capturas requeridas
├── results/               # salida de la prueba de carga (no se versiona)
├── tests/                 # 100 tests (61 del M6 + 39 de la API)
├── docs/                  # README del M6, diagramas, traza de ejemplo
├── Dockerfile · docker-compose.yml · .dockerignore
├── requirements.txt · .env.example
└── README.md
```

**Imports.** El núcleo del M6 quedó en la raíz, sin cambios de ubicación. `app/` lo importa con imports **absolutos**: `from graph import route_from_supervisor` es el grafo del M6 y `app.graph` es el de la API. Python no los confunde, porque `app` es un paquete y la raíz está en el `sys.path` al correr `uvicorn app.main:app` o `python -m app.worker` desde la carpeta del proyecto. Por eso no hizo falta moverlo a `core/`. El CLI del M6 (`python main.py "..."`) sigue funcionando igual.
