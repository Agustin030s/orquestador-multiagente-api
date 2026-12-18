# Orquestador Multi-Agente de Análisis e Investigación (LangGraph, topología jerárquica)

> Documentación del núcleo multi-agente (Pre-entrega 6). La API de la Pre-entrega 7 está en el [README principal](../README.md).

Pre-entrega 6 del curso AI Engineer. **Mesa de análisis de contratos** para *ConectaNet S.A.*, que tiene contratos con 10 proveedores de streaming. Un **supervisor** reparte el trabajo entre especialistas: un **investigador** encuentra cláusulas y datos de inflación, un **analista** calcula ajustes y proyecciones, un **sintetizador** redacta y un **validador** controla la respuesta antes de terminar.

> ⚠️ **Todos los datos son FICTICIOS, con fines educativos.** ConectaNet, los proveedores (StreamVista, CineNova, PantallaSur, OndaPlay, Mirador TV, Faro Media, Lumen+, Kairos Play, Atlas Streaming y Brisa TV), los contratos y los valores de la fuente de inflación simulada son inventados.

Ejemplo de consulta, que combina investigación con análisis y cómputo:

> *¿Qué contratos tienen ajuste por inflación y cuánto costaría cada uno en 12 meses con la inflación actual? ¿Cuál conviene renegociar primero?*

---

## 1. Diagrama del grafo

Generado con `python scripts/export_graph.py`, que usa `draw_mermaid()` y no necesita red. GitHub dibuja el bloque de abajo. La imagen está en [`docs/graph.png`](graph.png) y el texto Mermaid en [`docs/graph.mmd`](graph.mmd).

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	investigador(investigador)
	analista(analista)
	sintetizador(sintetizador)
	validador(validador)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	analista --> supervisor;
	investigador --> supervisor;
	sintetizador --> supervisor;
	supervisor -.-> __end__;
	supervisor -.-> analista;
	supervisor -.-> investigador;
	supervisor -.-> sintetizador;
	supervisor -.-> validador;
	validador --> supervisor;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

![Grafo del orquestador](graph.png)

- **Las líneas punteadas** son la arista condicional del supervisor. La decide `route_from_supervisor()`, cuyo retorno está tipado como `Literal["investigador", "analista", "sintetizador", "validador", "__end__"]`, y usa un `path_map` explícito.
- **Las líneas continuas** son aristas fijas: todo especialista y el validador **vuelven al supervisor**.

## 2. Topología elegida y por qué

Se usa una topología **jerárquica (supervisor)**: un nodo central decide en cada paso a quién delegar y con qué instrucción. Ningún agente llama a otro; se comunican **solo a través del estado compartido**.

| Alternativa | Qué es | Por qué NO para este caso |
|---|---|---|
| Secuencial fija (pipeline) | investigador → analista → redactor, siempre igual | No puede **volver atrás**. Si el analista descubre que falta un dato (el ajuste está en un anexo), el pipeline sigue igual y el dato queda inventado o vacío. Tampoco puede saltear pasos, por ejemplo en una consulta sin cálculos. |
| Cooperativa (red de pares) | los agentes conversan entre sí y deciden quién sigue | El orden no es controlable, cuesta asegurar que **termine** y la responsabilidad queda difusa. Validar el resultado es difícil porque no hay un punto central. |
| **Jerárquica (elegida)** | un supervisor delega y los especialistas reportan | Se detalla abajo. |

| Ventaja | Cómo se aprovecha aquí |
|---|---|
| **Control del orden** | El supervisor sigue una rúbrica, por ejemplo "no se analiza sin hallazgos", y puede reenviar a un especialista con una instrucción de refinamiento precisa. |
| **Validación central** | Todo pasa por el validador antes de `END`. El supervisor decide con el `ValidationReport`. |
| **Parada garantizada** | Hay límites en código (`MAX_STEPS`, `MAX_REVISIONS`) además del `recursion_limit` del grafo. El LLM propone y el código dispone. |
| **Trazabilidad** | Cada nodo agrega una `Contribution` con quién, qué, en qué paso, sus fuentes y cuándo. La traza JSON reconstruye toda la delegación. |

## 3. Agentes y herramientas

Cada especialista recibe **solo sus herramientas**: el analista no puede buscar y el investigador no puede calcular.

| Agente | Modelo | Responsabilidad | Herramientas | Qué escribe en el estado |
|---|---|---|---|---|
| **Supervisor** (`agents/supervisor_agent.py`) | Sonnet 5.5 | Decide el próximo agente y su instrucción, aplica guardrails y resuelve conflictos | (ninguna) | `next_agent`, `current_instruction`, `step_count`, `revision_counts`, `task_completed`, `contributions` |
| **Investigador** (`agents/research_agent.py`) | Haiku 5.5, ReAct | Encuentra cláusulas y datos externos, **con cita textual** | `buscar_clausulas`, `obtener_contrato`, `buscar_indice_inflacion` | `research_findings`, `contributions` |
| **Analista** (`agents/analyst_agent.py`) | Haiku 5.5, ReAct | Valida datos, calcula ajustes, proyecciones y ranking; **marca datos faltantes** en vez de inventar | `validar_datos_contrato`, `calcular_ajuste`, `proyectar_costo`, `comparar_contratos` | `analysis_results`, `contributions` (con `datos_faltantes`) |
| **Sintetizador** (`agents/synthesizer_agent.py`) | Sonnet 5.5 | Redacta la respuesta **solo** con hallazgos y resultados, y cita cada dato, por ejemplo `[CN-2026-003 §5]` | (ninguna) | `final_answer`, `contributions` |
| **Validador** (`agents/validator_agent.py`) | reglas + juez Haiku 5.5 | Controla números, citas, contradicciones y calidad | (ninguna) | `validation`, `contributions` |

**Detalles de diseño de los especialistas:**

- **ReAct con la API vigente.** Se usa `langchain.agents.create_agent`, que en LangChain 1.x reemplaza a `langgraph.prebuilt.create_react_agent` (el que menciona la consigna, hoy deprecado). Los dos arman el mismo bucle: el modelo decide, las herramientas ejecutan y se repite. Si el paquete `langchain` no está instalado, `agents/base.py` usa el equivalente de langgraph.
- **Límite propio de pasos internos.** Con `MAX_AGENT_STEPS=6`, el bucle ReAct no se dispara. Si llega al techo, se conserva lo hecho.
- **Dos fases y grounding.** Después del bucle ReAct, una extracción estructurada (`with_structured_output(..., method="json_schema")`) produce los `ResearchFinding` o `AnalysisResult`. Luego el **código verifica**:
  - Investigador: cada `cita_textual` tiene que aparecer **literalmente** en lo que devolvieron las herramientas. Si no, se descarta.
  - Analista: cada `valor` tiene que haber salido de una herramienta. El LLM decide **qué** calcular, pero **nunca** hace cuentas.
  - El dato de inflación lo arma el código a partir de la herramienta, no el LLM.
- **Herramientas robustas.** Todas usan `@tool` con un `args_schema` de Pydantic y docstrings que explican qué hacen, cuándo usarlas, cuándo NO y qué devuelven. Responden siempre `{"ok", "data", "error", "sugerencia"}` y **nunca lanzan excepciones** hacia el grafo.
- **Búsqueda semántica.** Usa Chroma persistente con embeddings de **Voyage AI** (`voyage-4`, con `input_type="document"` al indexar y `"query"` al consultar). Los chunks se arman por sección (500/50 tokens con tiktoken) y llevan los metadatos `proveedor`, `contrato_id`, `seccion` y `archivo`.
- **Inflación.** Se consulta con **Tavily** (`langchain-tavily`, clase `TavilySearch`) si hay `TAVILY_API_KEY`. Si no, se usa una **fuente simulada determinista**. Las dos devuelven fuente, período y `modo`, que queda registrado.

## 4. Estado compartido (`state.py`)

`OrchestratorState(MessagesState)` usa artefactos Pydantic (`Contribution`, `ResearchFinding`, `AnalysisResult`, `ValidationReport` y `SupervisorDecision`) que funcionan como el **contrato entre agentes**.

| Campo | Tipo | Reducer | Quién lo escribe |
|---|---|---|---|
| `messages` | `list[BaseMessage]` | `add_messages` (heredado) | todos (un resumen por nodo; **no** se le pasa a los especialistas) |
| `task` | `str` | último valor | entrada |
| `next_agent` | `Literal[...]` | último valor | supervisor |
| `current_instruction` | `str` | último valor | supervisor |
| `contributions` | `list[Contribution]` | **`operator.add`** (solo agregado) | todos |
| `research_findings` | `list[ResearchFinding]` | **`operator.add`** | investigador |
| `analysis_results` | `list[AnalysisResult]` | **`operator.add`** | analista |
| `final_answer` | `str \| None` | último valor | sintetizador |
| `validation` | `ValidationReport \| None` | último valor | validador |
| `revision_counts` | `dict[str, int]` | **`merge_counts`** (suma por clave) | supervisor |
| `step_count` | `int` | último valor | supervisor |
| `task_completed` | `bool` | último valor | supervisor |

- **Cada nodo devuelve SOLO sus claves.** Con `operator.add`, un nodo devuelve solo lo nuevo y LangGraph lo concatena: nadie borra lo que aportó otro, y dos nodos en paralelo no se pisan (hay un test para esto). `merge_counts` permite devolver el **incremento** (`{"investigador": 1}`) sin reescribir el diccionario.
- **Trazabilidad.** Cada `Contribution` registra `agent`, `step`, `summary`, `data` (herramientas usadas, descartes, datos faltantes, decisión y guardrails) y `sources`, más un timestamp UTC. `docs/ejemplo_traza.json` reconstruye la delegación completa.
- **Contexto mínimo, sin contaminación.** `context_for(state, agent)` le pasa a cada especialista **la tarea, la instrucción del supervisor y solo los artefactos que necesita**, nunca el historial crudo:

  | Especialista | Recibe |
  |---|---|
  | Investigador | Un índice de las fuentes ya cubiertas y los datos que le faltan al analista |
  | Analista | Los hallazgos |
  | Sintetizador | Hallazgos y resultados |

  Pasar todo el historial distrae, repite trabajo, encarece y propaga errores de otros agentes. Un test verifica que el historial no se filtre.
- **El supervisor no ve el historial crudo.** Recibe un **resumen estructurado**: aportes, fuentes cubiertas, contratos calculados, datos faltantes, la última validación (y si corresponde a la respuesta actual) y las revisiones usadas.

## 5. Supervisión y validación

### Rúbrica de suficiencia (en el prompt del supervisor)

- **Investigación:** ¿hay hallazgos con cita textual para **cada** contrato relevante? ¿Hay un dato de inflación con fecha? ¿Se verificó lo dudoso, como anexos y negaciones?
- **Análisis:** ¿hay un cálculo para **cada** contrato con ajuste? ¿Están declarados los supuestos? ¿Quedaron datos faltantes?
- **Síntesis:** ¿responde **todas** las partes de la pregunta? ¿Cita las fuentes?
- **Orden típico:** investigador → analista → sintetizador → validador → FINALIZAR, con la posibilidad de volver a un especialista con una instrucción de refinamiento.

### Condiciones de parada (evitan el "supervisor infinito")

Se aplican **en código, después de la decisión del LLM** (guardrails deterministas), porque el LLM puede equivocarse. Las paradas duras ni siquiera consultan al LLM, así que ahorran costo.

| # | Regla | Efecto |
|---|---|---|
| 1 | `step_count >= MAX_STEPS` (12) | Va al sintetizador con lo que haya, o termina con una **advertencia** |
| 2 | `revision_counts[agente] >= MAX_REVISIONS` (2) | Ese agente no vuelve; se sigue con la cadena |
| 3 | Validación aprobada **de la respuesta actual** (`answer_id`) | FINALIZAR |
| 4 | `recursion_limit` del grafo (25) | Red de seguridad final |
| + | Respuesta nueva sin validar | Siempre va al validador antes de terminar |
| + | Orden imposible (analista sin hallazgos, validar sin respuesta, validar dos veces lo mismo, terminar sin validar) | Se corrige el destino |
| + | Búsqueda que ya volvió vacía (proveedor sin contrato) | No se reintenta al investigador |
| + | Refinar al investigador o al analista cuando el sintetizador ya agotó sus revisiones | FINALIZAR con advertencia: el cambio no llegaría a la respuesta y solo gastaría tokens |

Cada corrección queda en `Contribution.data["guardrails"]` y se ve en vivo, por ejemplo: `guardrail: sintetizador -> investigador: conflicto pendiente`.

### Manejo de conflictos entre agentes

- **El analista marca `datos_faltantes`.** El supervisor reenvía al **investigador** con la instrucción de verificar con `obtener_contrato`, aunque el LLM haya propuesto otra cosa.
- **Hallazgos contradictorios** (el mismo contrato aparece "con ajuste" y "sin ajuste"). Va al investigador para leer el contrato completo.
- **El análisis contradice el texto** (se calculó con ajuste un contrato que no ajusta). Va al analista para recalcular.
- **Inflación de otro índice** (ej. el IPC en un contrato que ajusta por CPI). El analista lo detecta **en código** (`inflacion_incoherente`): identifica el contrato de cada `proyectar_costo` por su precio y compara la inflación usada con la del índice de su cláusula. Descarta esos resultados y el ranking, y el supervisor lo devuelve al analista para recalcular. Lo destapó el umbral nuevo de grounding: el supervisor había dictado "calculá con IPC 2,2 %" para todos los contratos, y ahora su prompt le prohíbe fijar valores de inflación.
- **Regla de precedencia:** **texto del contrato > resultado calculado > redacción del LLM**.
- Cada conflicto y su resolución quedan registrados como una `Contribution` del supervisor, y cada conflicto se intenta resolver **una sola vez**, así que no hay bucles.

### Validación (`agents/validator_agent.py`) en dos capas

1. **Reglas deterministas** (gratis y sin opinión):
   - cada número de la respuesta es trazable a `analysis_results` o a un hallazgo (se aceptan formatos argentino e inglés);
   - cada contrato mencionado tiene un hallazgo con cita **y** está citado en la respuesta;
   - no hay contradicciones entre hallazgos ni entre hallazgos y análisis;
   - las citas usan el formato correcto: `[CN-2026-NNN §N]`, `[CN-2026-NNN Anexo I]` o `[fuente: ...]`.
2. **Juez LLM (Haiku)** con una rúbrica de 1 a 5 en **completitud, grounding, coherencia y claridad**. Solo se ejecuta si pasan las reglas. Cada criterio tiene su umbral (`umbrales_juez`):
   - **grounding ≥ `MIN_GROUNDING_SCORE` (4)**. Es el criterio más exigente, porque en un análisis de contratos un dato sin respaldo es peor que una redacción mejorable. Nunca queda por debajo del umbral general.
   - completitud, coherencia y claridad ≥ `MIN_JUDGE_SCORE` (3).

   La escala de grounding está anclada en el prompt del juez. Un 3 significa que al menos una afirmación va más allá de los datos (una interpretación, una explicación de cálculo que no figura en el resultado o un supuesto no declarado), y eso ya **rechaza**. Con grounding < 5, el juez tiene que copiar la afirmación sin respaldo en `issues`. El rechazo indica qué criterio falló y contra qué umbral (`bajo umbral: grounding 3 < 4`), y los umbrales usados quedan en la `Contribution` del validador.

Devuelve un `ValidationReport` con `passed`, `scores`, `issues`, `agent_to_refine` (si hay varios problemas, el de más arriba en la cadena) y un `feedback` accionable, que le llega por `context_for` **solo** al agente a refinar.

## 6. Cómo ejecutar

### Entorno (Python 3.12)

```bash
# Windows (PowerShell)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Configuración

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Completá `ANTHROPIC_API_KEY` y `VOYAGE_API_KEY`. `TAVILY_API_KEY` es opcional.

| Variable | Default | Para qué |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `openai` solo como alternativa opcional (`pip install langchain-openai`) |
| `ANTHROPIC_API_KEY` | (obligatoria) | LLM principal |
| `SUPERVISOR_MODEL` | `claude-sonnet-5-5` | Supervisor y sintetizador |
| `SPECIALIST_MODEL` | `claude-haiku-5-5` | Investigador, analista y juez |
| `VOYAGE_API_KEY` | (obligatoria) | Embeddings para la ingesta y `buscar_clausulas` |
| `EMBEDDING_MODEL` | `voyage-4` | Modelo de embeddings (guardado en la colección) |
| `TAVILY_API_KEY` | (vacía) | Inflación real; sin ella se usa la fuente simulada |
| `MAX_STEPS` / `MAX_REVISIONS` / `RECURSION_LIMIT` | 12 / 2 / 25 | Límites de parada |
| `MAX_AGENT_STEPS` / `MAX_TOKENS` | 6 / 8192 | Pasos internos ReAct y tope de salida |
| `MIN_JUDGE_SCORE` / `MIN_GROUNDING_SCORE` | 3 / 4 | Nota mínima del juez: general y de grounding (más estricta) |

Las keys se leen **solo** del `.env` y nunca se escriben en el código, los logs ni las trazas. Los modelos **no** reciben `temperature`, porque los modelos actuales de Anthropic la rechazan con un error 400.

### Ejecución

```bash
python scripts/generate_contracts.py   # 10 contratos ficticios + eval/ground_truth.json (se autoverifica)
python scripts/ingest.py               # Chroma + Voyage (no reindexa si ya existe; --reindex para forzar)
python scripts/export_graph.py         # docs/graph.mmd y docs/graph.png

python main.py "¿Qué contratos tienen ajuste por inflación y cuánto costaría cada uno en 12 meses con la inflación actual? ¿Cuál conviene renegociar primero?"
python main.py "..." --trace           # opcional: trazas en Arize Phoenix (http://localhost:6006)

python -m unittest discover tests      # 61 tests, sin API keys
jupyter notebook demo.ipynb            # demo con los 4 casos
```

`main.py` muestra la delegación en vivo: la decisión del supervisor y su porqué, las herramientas de cada agente, los guardrails, los conflictos, la validación y la respuesta final. La traza completa se guarda en `docs/trazas/`.

Para `--trace` hace falta tener Phoenix corriendo (`pip install arize-phoenix` y luego `phoenix serve`). Si no está, se avisa y se sigue sin trazas.

### Tests (sin API keys)

`python -m unittest discover tests` usa LLMs simulados, pero corre el **bucle ReAct y las herramientas reales** que no necesitan keys:

- calculadoras contra casos conocidos (con y sin tope, frecuencias mensual, trimestral, semestral y anual);
- `validar_datos_contrato` con datos incompletos e incoherentes;
- la elección del dato de inflación entre resultados web (último dato mensual, páginas viejas y datos anuales descartados);
- el control de índice: una proyección con la inflación de otro índice se detecta y vuelve al analista;
- los reducers, incluidos dos nodos en paralelo;
- `context_for` (que no filtre el historial);
- las reglas del validador y los guardrails del supervisor;
- los umbrales del juez: grounding 3 rechaza aunque el resto sea 5, grounding 4 aprueba, y el umbral se configura desde el entorno;
- el grafo completo: flujo feliz, refinamiento por datos faltantes, corte por `MAX_STEPS`, corte por `MAX_REVISIONS`, validación fallida con refinamiento y rechazo del juez por grounding con refinamiento.

## 7. Resultados y ejemplo de traza

Corridas reales del 18/12/2026 con `claude-sonnet-5-5`, `claude-haiku-5-5` y `voyage-4`, ejecutando el notebook con `jupyter nbconvert --execute`. La inflación es **real (Tavily)**: IPC 2,2 % (INDEC, octubre de 2026) y CPI 0,4 % (octubre de 2026, fuente secundaria). El juez usa umbrales de 4 en grounding y de 3 en el resto. Las salidas completas están en [`demo.ipynb`](../demo.ipynb).

| Caso | Pasos del supervisor | Revisiones | Recorrido | Validación | Tiempo |
|---|---|---|---|---|---|
| 1. Principal (inflación, costo a 12 meses, prioridad) | 5 | — | investigador → analista → sintetizador → validador | ✅ (juez 5/5/5/5) | 160 s |
| 2. Refinamiento (ajuste en el ANEXO, `demo_busqueda_incompleta`) | 9 | investigador=1, analista=1, sintetizador=1 | investigador → analista → **investigador** → analista → sintetizador → validador ❌ → **sintetizador** → validador ✅ | ✅ (5/4/4/4) | 122 s |
| 3. Fuera de alcance ("¿Qué dice el contrato con Netflix?") | 6 | sintetizador=1 | investigador → sintetizador → validador ❌ → **sintetizador** → validador ✅ | ✅ (5/5/5/5) | 21 s |
| 4. Validación fallida (`demo_omitir_citas`) | 8 | analista=1, sintetizador=1 | investigador → analista → **analista** → sintetizador → validador ❌ → **sintetizador** → validador ✅ | ✅ (5/5/5/5) | 136 s |

**Lo que muestran estas corridas:**

- **Caso 2.** El analista no pudo calcular porque el ajuste está en el anexo. El supervisor registró el conflicto y mandó al investigador, que leyó el anexo, y el analista calculó. Después la regla de números rechazó cifras que el sintetizador había agregado sin respaldo (por ejemplo, costos parciales), y la segunda redacción se aprobó.
- **Caso 3.** Se mencionó Netflix y no existe ese contrato. El sintetizador listó los 10 proveedores disponibles sin citarlos, la regla de citas lo rechazó y la segunda redacción respondió sin ellos.
- **Caso 4.** El analista proyectó CN-2026-001 con 10 % mensual, que es el tope de otro contrato y no la inflación. El **control de índice** lo detectó en código, descartó esos resultados y el analista recalculó con el CPI. Después vino el rechazo forzado por citas, que es lo que el caso busca mostrar.

**Respuesta del caso principal.** La clasificación de contratos coincide con el ground truth. Seis tienen ajuste: 001, 002, 003, 006, 008 (vía Anexo I) y 009. El 005 menciona la inflación para **negar** el ajuste, y el sistema no cayó en la trampa. Cada contrato se proyectó con la inflación de **su** índice, y el ranking de renegociación es:

1. CN-2026-003, PantallaSur: +11,77 %, ARS 1.255.371.598,55, con ajuste mensual topado en 2 % en los meses 2 a 12.
2. CN-2026-002, CineNova: +10,58 %, sin tope, con ajustes de 6,7463 % en los meses 4, 7 y 10.
3. CN-2026-009: +5,0 %, con el tope del 10 % aplicado en el mes 7.
4. CN-2026-008: +1,82 %, con ajustes de 1,2048 % en los meses 4, 7 y 10.
5. CN-2026-001: +1,21 %.
6. CN-2026-006: 0 %, porque su ajuste anual cae después del mes 12.

**Extracto de [`docs/ejemplo_traza.json`](ejemplo_traza.json)** (caso principal, secuencia de delegación):

```json
[
  {"nodo": "supervisor",   "aporte": "-> investigador: Es el primer paso y no hay hallazgos ni dato de inflación..."},
  {"nodo": "investigador", "aporte": "23 hallazgos verificados (CN-2026-001 ... CN-2026-010)",
   "herramientas": ["buscar_clausulas", "buscar_indice_inflacion", "buscar_indice_inflacion", "buscar_clausulas", "obtener_contrato", "buscar_clausulas"]},
  {"nodo": "supervisor",   "aporte": "-> analista: Hay hallazgos con cita de los 10 contratos y dato de inflación con fecha para IPC y CPI..."},
  {"nodo": "analista",     "aporte": "24 resultados calculados (CN-2026-001, 002, 003, 006, 008, 009)",
   "herramientas": ["validar_datos_contrato x6", "proyectar_costo x6", "comparar_contratos"]},
  {"nodo": "supervisor",   "aporte": "-> sintetizador: ...el analista calculó los 6 contratos con ajuste y no quedan datos faltantes..."},
  {"nodo": "sintetizador", "aporte": "Respuesta redactada (3628 caracteres, 34 citas)"},
  {"nodo": "supervisor",   "aporte": "-> validador", "guardrails": ["decisión determinista (validar_antes_de_terminar)"]},
  {"nodo": "validador",    "aporte": "APROBADA | juez: {completitud: 5, grounding: 5, coherencia: 5, claridad: 5}",
   "umbrales": {"completitud": 3, "grounding": 4, "coherencia": 3, "claridad": 3}},
  {"nodo": "supervisor",   "aporte": "-> FINALIZAR", "guardrails": ["decisión determinista (validacion_aprobada)"]}
]
```

Así quedan registrados los conflictos en `docs/trazas/` (el notebook regenera esa carpeta, que no se versiona):

```jsonc
// caso 2: el analista no puede calcular y el investigador verifica el anexo
{"agent": "analista", "step": 2, "data": {"datos_faltantes": ["CN-2026-008: falta indice, frecuencia_meses | ..."]}}
{"agent": "supervisor", "step": 3,
 "summary": "Conflicto: El analista no pudo calcular por datos faltantes: CN-2026-008 ... Resolución: investigador -> Verificá con obtener_contrato el texto COMPLETO (incluidos anexos)...",
 "data": {"regla_precedencia": "texto del contrato > resultado calculado > redacción del LLM", "resuelve": "investigador"}}

// caso 4: el control de índice descarta una proyección con la inflación equivocada
{"agent": "analista", "step": 2, "summary": "3 resultados calculados (CN-2026-006); INFLACIÓN DE OTRO ÍNDICE en 1 contrato(s)...",
 "data": {"inflacion_incoherente": ["CN-2026-001: se proyectó con 10.0% mensual, pero ajusta por CPI (0.4%)"]}}
```

**Errores controlados:** `ANTHROPIC_API_KEY=invalida python main.py "..."` termina con `ERROR: La API key es inválida o no tiene permisos...` (código de salida 1, sin traceback).

## 8. Costo estimado y limitaciones

**Costo por consulta.** Se calcula con los tokens medidos en las corridas reales (`UsageMetadataCallbackHandler`) y los precios de Anthropic por millón de tokens: Sonnet 5.5 USD 2 / 10 y Haiku 5.5 USD 0,10 / 0,50 (entrada / salida). Los embeddings de Voyage para una consulta son despreciables.

| Caso | Sonnet (entrada / salida) | Haiku (entrada / salida) | Costo aprox. |
|---|---|---|---|
| 1. Principal | 20.258 / 3.802 | 124.002 / 29.282 | **USD 0,11** |
| 2. Refinamiento | 22.666 / 5.511 | 84.439 / 13.846 | USD 0,12 |
| 3. Fuera de alcance | 8.494 / 1.290 | 9.437 / 727 | USD 0,03 |
| 4. Validación fallida | 22.438 / 5.291 | 96.605 / 19.167 | USD 0,12 |

Cada revisión cuesta unos USD 0,01 a 0,03, la mayor parte por la nueva redacción de Sonnet. Un umbral de grounding más estricto puede sumar alguna revisión, pero `MAX_REVISIONS` acota ese gasto, y el guardrail 5 evita refinar datos que ya no llegarían a la respuesta.

Aunque Haiku procesa la mayoría de los tokens (lee los contratos y los resultados de las herramientas), el costo lo explica sobre todo Sonnet, que razona y redacta. Las decisiones deterministas del supervisor (validar y terminar) no consultan al LLM. Precios a verificar en https://platform.claude.com/docs/en/about-claude/pricing.

**Limitaciones:**

- **Inflación simulada.** Sin `TAVILY_API_KEY`, los valores (IPC 2,3 % y CPI 0,3 % mensual) son **ficticios** y se marcan `modo: simulado` en la traza y en la respuesta. Con Tavily (`time_range="year"`), `elegir_dato_inflacion` elige entre los resultados con reglas auditables: descarta las páginas que no mencionan el año actual ni el anterior, puntúa cada porcentaje por su contexto (+2 si dice "último", +1 si dice "mensual", −3 si dice "anual", "interanual" o "acumulado") y toma como período la fecha más cercana al valor. Antes se tomaba el primer % de la página, y el juez con el umbral nuevo detectó que así llegaban un promedio del año y un CPI de 2022; los tests usan esos fragmentos reales. Sigue siendo una extracción heurística de texto web: la fuente y el período se citan siempre para que se puedan verificar. Si no hay un dato reciente interpretable, se usa la fuente simulada.
- **Supuestos del cálculo.** La inflación mensual es constante, los suscriptores son el mínimo garantizado y no hay tipo de cambio: el ranking compara **incremento %** para no mezclar ARS con USD.
- **Variabilidad del LLM.** El recorrido exacto (cuántas herramientas, si hace falta una revisión) puede variar entre corridas. Los guardrails garantizan que termine y el validador, que lo entregado esté respaldado.
- **Flags de demostración.** Los casos de refinamiento y de validación fallida del notebook se fuerzan con flags (`demo_busqueda_incompleta`, `demo_omitir_citas`). Sin ellos, el investigador suele encontrar el anexo en la primera pasada.
- **El checkpointer está en memoria.** `MemorySaver`, con un `thread_id` por consulta, sirve para leer el estado final y retomar dentro del proceso. Para retomar entre procesos, cambiarlo por `SqliteSaver` (`langgraph-checkpoint-sqlite`).
- **El validador no es infalible.** Las reglas numéricas toleran redondeos de alrededor del 0,5 % e ignoran enteros chicos (0 a 12) y años. Un número inventado que coincida por casualidad con uno real pasaría.

## Estructura

```
orquestador-multiagente/
├── state.py              # esquema del estado compartido, reducers y context_for
├── agents/               # un módulo por nodo del grafo:
│   ├── supervisor_agent.py   # supervisor: rúbrica, guardrails y conflictos
│   ├── research_agent.py     # investigador (ReAct)
│   ├── analyst_agent.py      # analista (ReAct)
│   ├── synthesizer_agent.py  # sintetizador
│   ├── validator_agent.py    # validador: reglas deterministas + juez LLM con umbrales
│   └── base.py               # bucle ReAct, extracción estructurada y grounding
├── tools/                # search_tools (Chroma/Voyage, contrato completo, inflación) y analysis_tools
├── graph.py              # build_graph(): StateGraph, aristas condicionales, checkpointer
├── main.py               # CLI con astream(stream_mode="updates") y trazas JSON
├── config.py / llm.py / vectorstore.py
├── scripts/              # generate_contracts.py, ingest.py, export_graph.py
├── data/contracts/       # 10 contratos ficticios (.md)
├── eval/ground_truth.json
├── docs/                 # graph.mmd, graph.png, ejemplo_traza.json
├── demo.ipynb
└── tests/                # unittest, sin API keys
```
