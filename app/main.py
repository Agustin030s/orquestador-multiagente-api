"""API REST del orquestador multi-agente (FastAPI).

    uvicorn app.main:app --reload          # desarrollo
    docker compose up -d                   # redis + phoenix + api (+ worker)

Por qué TODO es async: FastAPI corre los `async def` en un único event loop.
Una llamada síncrona adentro (redis.Redis, requests, time.sleep, Chroma...)
congela ese loop y frena a TODAS las peticiones, y también a los workers
in-process, que comparten el loop. Por eso se usan solo clientes async
(redis.asyncio, httpx.AsyncClient) y lo bloqueante va con asyncio.to_thread.

Los endpoints nunca ejecutan el grafo: POST /tasks encola y responde 202. Un
análisis tarda minutos; una petición HTTP abierta todo ese tiempo se cortaría
por timeouts de proxies y clientes, y no sobreviviría a un reinicio.
"""
import asyncio
import inspect
import logging
import os
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Body, FastAPI, Header, HTTPException, Path, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.hitl import aplicar_decision
from app.job_store import JobNoEncontrado, TransicionInvalida
from app.observability import EstadoObservabilidad, init_observability, phoenix_accesible
from app.schemas import (
    ApprovalRequest, ErrorResponse, Health, HealthComponent, JobRecord, JobStatus, TaskAccepted, TaskCreate, TaskList,
)
from app.worker import Servicios, WorkerPool, crear_servicios, recuperar_jobs
from config import get_api_settings

logger = logging.getLogger("app")

FabricaServicios = Callable[[], Awaitable[Servicios]]

RESPUESTAS_ERROR = {
    401: {"model": ErrorResponse, "description": "Falta X-Approval-Key o es incorrecta."},
    404: {"model": ErrorResponse, "description": "No existe un job con ese ID (o ya venció su TTL)."},
    409: {"model": ErrorResponse, "description": "El job no está esperando aprobación."},
    422: {"model": ErrorResponse, "description": "El cuerpo de la petición no es válido."},
}


async def _precalentar(servicios: Servicios) -> None:
    """Carga en un HILO lo que es bloqueante y se usa en cada consulta (índice de
    contratos y colección de Chroma). Así la primera petición no frena el loop, y
    si falta el índice se avisa al arrancar, no en medio de un job."""
    from tools.search_tools import indice_contratos
    from vectorstore import abrir_vectorstore

    try:
        await asyncio.to_thread(indice_contratos)
        await asyncio.to_thread(abrir_vectorstore)
    except Exception as exc:  # noqa: BLE001 - se avisa; los jobs que lo necesiten fallarán con mensaje claro
        logger.warning("No se pudo precargar la base vectorial: %s", exc)


_FASTAPI_CON_TELEMETRIA = "telemetry" in inspect.signature(FastAPI.__init__).parameters


def _excluir_de_trazas(scope) -> bool:
    """FastAPI (>= 0.16x) traza cada petición HTTP por su cuenta (telemetría nativa).

    El polling de GET /tasks/{id} y GET /health generaba cientos de trazas sueltas que
    tapaban las de los jobs en Phoenix. Se excluyen los GET; los POST (crear y aprobar)
    se conservan: son pocos y muestran la auditoría de la API.
    """
    return scope.get("type") == "http" and scope.get("method") in {"GET", "HEAD", "OPTIONS"}


def crear_app(fabrica_servicios: FabricaServicios | None = None, *, precalentar: bool = True) -> FastAPI:
    """Crea la app. Los tests inyectan `fabrica_servicios` (fakeredis + MemorySaver +
    LLMs simulados); en producción se conectan Redis, AsyncRedisSaver y Claude."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        api = get_api_settings()
        # 1) Observabilidad primero, para trazar también el arranque. Nunca falla.
        observabilidad = await init_observability(api) if fabrica_servicios is None \
            else EstadoObservabilidad("none", False, "tests")
        # 2) Redis + checkpointer + grafo: se crean UNA vez y se comparten.
        servicios = await (fabrica_servicios or (lambda: crear_servicios(api)))()
        servicios.observabilidad = observabilidad
        if precalentar:
            await _precalentar(servicios)
        # 3) Workers in-process (WORKER_CONCURRENCY=0 => solo workers externos).
        await recuperar_jobs(servicios.store)
        pool = WorkerPool(servicios, servicios.api.worker_concurrency, prefijo=f"api-{os.getpid()}")
        pool.iniciar()
        app.state.servicios, app.state.pool = servicios, pool
        try:
            yield
        finally:
            # Apagado ordenado: primero los workers (terminan o se cancelan), después las conexiones.
            await pool.detener(servicios.api.shutdown_grace_seconds)
            await servicios.cerrar()
            observabilidad.apagar()

    app = FastAPI(
        title="Orquestador multi-agente de contratos (ConectaNet)",
        version="7.0.0",
        description="Expone el sistema multi-agente del M6 (supervisor, investigador, analista, sintetizador y "
                    "validador) como API asíncrona: las tareas se encolan en Redis, las ejecutan workers y las "
                    "acciones críticas esperan aprobación humana (HITL).",
        lifespan=lifespan,
        # Solo si esta versión de FastAPI tiene telemetría nativa (las anteriores no la traen).
        **({"telemetry": {"exclude": _excluir_de_trazas}} if _FASTAPI_CON_TELEMETRIA else {}),
    )
    _registrar_errores(app)
    _registrar_rutas(app)
    return app


# ---------------------------------------------------------------------------
# Manejo de errores uniforme: {"error": "<código>", "detail": "..."}; nunca un traceback.
# ---------------------------------------------------------------------------
CODIGOS = {400: "bad_request", 401: "unauthorized", 404: "not_found", 409: "conflict",
           422: "validation_error", 503: "service_unavailable"}


def _registrar_errores(app: FastAPI) -> None:
    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, headers=exc.headers,
                            content={"error": CODIGOS.get(exc.status_code, "error"), "detail": exc.detail})

    @app.exception_handler(RequestValidationError)
    async def validacion(_: Request, exc: RequestValidationError) -> JSONResponse:
        errores = [{"campo": ".".join(str(p) for p in e["loc"][1:]) or "body", "mensaje": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"error": "validation_error", "detail": errores})

    @app.exception_handler(JobNoEncontrado)
    async def no_encontrado(_: Request, exc: JobNoEncontrado) -> JSONResponse:
        return JSONResponse(status_code=404, content={"error": "not_found", "detail": f"No existe el job {exc}."})

    @app.exception_handler(TransicionInvalida)
    async def conflicto(_: Request, exc: TransicionInvalida) -> JSONResponse:
        return JSONResponse(status_code=409, content={"error": "conflict", "detail": str(exc)})

    @app.exception_handler(Exception)
    async def inesperado(_: Request, exc: Exception) -> JSONResponse:
        # El detalle va al log del servidor; al cliente, un mensaje genérico (sin traceback).
        logger.exception("Error no controlado")
        return JSONResponse(status_code=500, content={"error": "internal_error",
                                                      "detail": "Error interno. El detalle quedó en el log del servidor."})


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
def _servicios(request: Request) -> Servicios:
    return request.app.state.servicios


def _verificar_clave_aprobacion(clave: str | None) -> None:
    esperada = os.environ.get("APPROVAL_API_KEY", "").split("#")[0].strip()
    if not esperada:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            "Las aprobaciones están deshabilitadas: configurá APPROVAL_API_KEY en el .env.")
    # compare_digest compara en tiempo constante: no filtra la clave por diferencias de tiempo.
    if not clave or not secrets.compare_digest(clave.encode(), esperada.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Falta el header X-Approval-Key o es incorrecto.",
                            headers={"WWW-Authenticate": "ApiKey"})


def _registrar_rutas(app: FastAPI) -> None:
    @app.post(
        "/tasks", status_code=status.HTTP_202_ACCEPTED, response_model=TaskAccepted, tags=["tareas"],
        summary="Crear una tarea (se encola y responde al instante)",
        responses={422: RESPUESTAS_ERROR[422], 202: {"content": {"application/json": {"example": {
            "job_id": "3f67b2a556634c218900684ef73767e6", "status": "PENDING",
            "status_url": "/tasks/3f67b2a556634c218900684ef73767e6", "idempotent_replay": False}}}}},
    )
    async def crear_tarea(
        request: Request,
        tarea: Annotated[TaskCreate, Body(openapi_examples={
            "calculo": {"summary": "Costo de un contrato", "value": {
                "query": "¿Cuánto costará el contrato con StreamVista en los próximos 12 meses con la inflación actual?"}},
            "accion": {"summary": "Pide una acción (dispara HITL)", "value": {
                "query": "Calculá cuánto costaría cada contrato con ajuste por inflación en 12 meses y registrá una "
                         "solicitud de renegociación para el que más conviene renegociar."}},
        })],
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", max_length=200,
                                                      description="Si el cliente reintenta con la misma key, "
                                                                  "recibe el mismo job (no se duplica).")] = None,
    ) -> TaskAccepted:
        servicios = _servicios(request)
        job, creado = await servicios.store.crear(tarea.query, idempotency_key)
        return TaskAccepted(job_id=job.job_id, status=job.status, status_url=f"/tasks/{job.job_id}",
                            idempotent_replay=not creado)

    @app.get("/tasks/{job_id}", response_model=JobRecord, tags=["tareas"], summary="Estado de una tarea",
             responses={404: RESPUESTAS_ERROR[404]})
    async def ver_tarea(request: Request, job_id: Annotated[str, Path(max_length=64)]) -> JobRecord:
        job = await _servicios(request).store.obtener(job_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No existe el job {job_id}.")
        return job

    @app.get("/tasks", response_model=TaskList, tags=["tareas"], summary="Listar tareas (ej. la bandeja de aprobación)")
    async def listar_tareas(
        request: Request,
        status_: Annotated[JobStatus | None, Query(alias="status", description="Ej. AWAITING_APPROVAL")] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> TaskList:
        jobs = await _servicios(request).store.listar(status_, limit)
        return TaskList(items=jobs, total=len(jobs))

    @app.post(
        "/tasks/{job_id}/approve", response_model=JobRecord, tags=["aprobación"],
        summary="Aprobar o rechazar una tarea en espera (HITL)",
        responses={k: RESPUESTAS_ERROR[k] for k in (401, 404, 409, 422)},
    )
    async def aprobar(
        request: Request,
        job_id: Annotated[str, Path(max_length=64)],
        decision: Annotated[ApprovalRequest, Body(openapi_examples={
            "aprobar": {"summary": "Aprobar", "value": {"approved": True, "comment": "OK, adelante.",
                                                        "approver": "compras@conectanet"}},
            "rechazar": {"summary": "Rechazar", "value": {"approved": False, "comment": "No renegociar todavía.",
                                                          "approver": "compras@conectanet"}},
        })],
        x_approval_key: Annotated[str | None, Header(alias="X-Approval-Key")] = None,
    ) -> JobRecord:
        _verificar_clave_aprobacion(x_approval_key)
        # 404 / 409 los traducen los handlers de JobNoEncontrado / TransicionInvalida.
        return await aplicar_decision(_servicios(request).store, job_id, decision)

    @app.get("/health", response_model=Health, tags=["operación"], summary="Estado de Redis, checkpointer, Phoenix y workers",
             responses={503: {"model": Health, "description": "Redis o el checkpointer no responden."}})
    async def health(request: Request) -> JSONResponse:
        servicios = _servicios(request)
        try:
            await servicios.redis.ping()
            redis_ok = HealthComponent(ok=True, detalle="PONG")
            en_cola = await servicios.store.largo_cola()
        except Exception as exc:  # noqa: BLE001 - /health informa, no falla
            redis_ok, en_cola = HealthComponent(ok=False, detalle=type(exc).__name__), None
        checkpointer = await _estado_checkpointer(servicios.checkpointer)
        observabilidad = await _estado_observabilidad(servicios)
        sano = redis_ok.ok and checkpointer.ok
        cuerpo = Health(status="ok" if sano else "degraded", redis=redis_ok, checkpointer=checkpointer,
                        observabilidad=observabilidad, workers_activos=request.app.state.pool.activos,
                        jobs_en_cola=en_cola)
        return JSONResponse(status_code=200 if sano else 503, content=cuerpo.model_dump())


async def _estado_checkpointer(checkpointer: Any) -> HealthComponent:
    nombre = type(checkpointer).__name__
    indice = getattr(checkpointer, "checkpoints_index", None)
    if indice is None:
        return HealthComponent(ok=True, detalle=nombre)
    try:
        existe = await indice.exists()
        return HealthComponent(ok=bool(existe), detalle=f"{nombre}: índice {'OK' if existe else 'NO existe'}")
    except Exception as exc:  # noqa: BLE001
        return HealthComponent(ok=False, detalle=f"{nombre}: {type(exc).__name__}")


async def _estado_observabilidad(servicios: Servicios) -> HealthComponent:
    estado = servicios.observabilidad
    if estado is None or estado.backend != "phoenix":
        return HealthComponent(ok=bool(estado and estado.activo), detalle=estado.detalle if estado else "sin inicializar")
    accesible, detalle = await phoenix_accesible(servicios.api)
    return HealthComponent(ok=estado.activo and accesible, detalle=detalle)


app = crear_app()
