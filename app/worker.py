"""Worker: consume la cola de Redis, ejecuta el grafo y actualiza el estado del job.

Patrón productor/consumidor:
- la API (productor) hace LPUSH queue:tasks y responde 202 al instante;
- los workers (consumidores) hacen BRPOP, ejecutan el grafo y escriben el resultado.

Dos modos con la MISMA lógica:
1. In-process (por defecto): N tareas asyncio dentro del proceso de la API
   (WORKER_CONCURRENCY), que arrancan y se apagan con el lifespan de FastAPI.
2. Proceso separado: `python -m app.worker`, para escalar API y workers por
   separado (en docker-compose es el servicio `worker`).

Garantía principal: TODA excepción termina en FAILED con tipo y mensaje. El
cliente que hace polling nunca queda esperando un job "fantasma".
"""
import asyncio
import logging
import os
import signal
import sys
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from agents.validator_agent import answer_id
from app.graph import build_api_graph, cerrar_checkpointer, crear_checkpointer_redis, estado_inicial_api
from app.job_store import JobStore
from app.observability import (
    EstadoObservabilidad, atributos_job, contexto_job, init_observability, marcar_error, sumar_uso,
    trace_id_actual, tracer, trazado,
)
from app.schemas import ESTADOS_TERMINALES, ErrorInfo, JobRecord, JobStatus
from config import ApiSettings, Settings, get_api_settings, get_settings
from llm import LLMs, describir_error

logger = logging.getLogger(__name__)


@dataclass
class Servicios:
    """Todo lo que comparten la API y los workers (se crea UNA vez por proceso)."""

    store: JobStore
    grafo: Any
    api: ApiSettings
    settings: Settings
    redis: Any
    checkpointer: Any
    observabilidad: EstadoObservabilidad | None = None
    _cierres: list[Any] = field(default_factory=list)

    async def cerrar(self) -> None:
        for cierre in reversed(self._cierres):
            try:
                await cierre()
            except Exception:  # noqa: BLE001 - al apagar, un error no debe impedir cerrar lo demás
                logger.debug("Error al cerrar un recurso", exc_info=True)


async def crear_servicios(api: ApiSettings | None = None, settings: Settings | None = None,
                          llms: LLMs | None = None) -> Servicios:
    """Conexiones reales: Redis (async), AsyncRedisSaver y el grafo compilado."""
    from redis.asyncio import Redis

    api = api or get_api_settings()
    settings = settings or get_settings()
    redis = Redis.from_url(api.redis_url, decode_responses=True)
    try:
        await redis.ping()
    except Exception as exc:
        await redis.aclose()
        raise RuntimeError(f"No se pudo conectar a Redis en REDIS_URL ({type(exc).__name__}). "
                           "¿Está corriendo? Ver README: docker compose up -d redis") from exc
    checkpointer = await crear_checkpointer_redis(api)
    grafo = build_api_graph(checkpointer, llms or LLMs.por_defecto(settings), settings, api, redis)
    servicios = Servicios(JobStore(redis, ttl_seconds=api.job_ttl_seconds, queue_key=api.queue_key),
                          grafo, api, settings, redis, checkpointer)
    servicios._cierres += [redis.aclose, lambda: cerrar_checkpointer(checkpointer)]
    return servicios


# ---------------------------------------------------------------------------
# Resultado y errores
# ---------------------------------------------------------------------------
def resumen_resultado(valores: dict[str, Any]) -> dict[str, Any]:
    """Lo que ve el cliente en `result` cuando el job termina (DONE o REJECTED)."""
    respuesta = valores.get("final_answer")
    v = valores.get("validation")
    contribuciones = valores.get("contributions") or []
    agentes: list[str] = []
    for c in contribuciones:
        if c.agent not in agentes:
            agentes.append(c.agent)
    return {
        "respuesta": respuesta,
        "validada": bool(respuesta and v and v.passed and v.answer_id == answer_id(respuesta)),
        "scores": v.scores if v else {},
        "agentes": agentes,
        "pasos_supervisor": valores.get("step_count", 0),
        "revisiones": valores.get("revision_counts") or {},
        "advertencias": [n for c in contribuciones for n in c.data.get("guardrails") or [] if "ADVERTENCIA" in n],
        "estimacion_costo": valores.get("estimacion_costo"),
        "accion_propuesta": valores.get("accion_propuesta"),
        "accion_ejecutada": valores.get("accion_ejecutada"),
        "aprobaciones": valores.get("aprobaciones") or [],
        "rechazada": bool(valores.get("rechazada")),
    }


def describir_fallo(exc: BaseException, api: ApiSettings, settings: Settings) -> ErrorInfo:
    """Tipo + mensaje claro. Nunca un traceback ni un secreto hacia el cliente."""
    if isinstance(exc, TimeoutError):
        mensaje = f"El job superó JOB_TIMEOUT_SECONDS ({api.job_timeout_seconds} s) y se canceló."
    elif isinstance(exc, GraphRecursionError):
        mensaje = f"El grafo alcanzó el recursion_limit ({settings.recursion_limit}) sin terminar."
    else:
        mensaje = describir_error(exc)
        if mensaje.startswith("Error inesperado"):
            mensaje = f"{type(exc).__name__}: {str(exc)[:300]}"
    return ErrorInfo(tipo=type(exc).__name__, mensaje=mensaje)


# ---------------------------------------------------------------------------
# Ejecución de un job
# ---------------------------------------------------------------------------
@trazado("worker.preparar_entrada")
async def _preparar_entrada(grafo: Any, config: dict, job: JobRecord) -> tuple[str, Any]:
    """Decide desde dónde arrancar MIRANDO EL CHECKPOINT (la fuente de verdad):

    - "nuevo": no hay estado guardado para este thread -> se arranca de cero.
    - "reanudar": hay una pausa (interrupt) y una aprobación que le corresponde
      -> Command(resume=decisión).
    - "esperando": hay una pausa pero no hay decisión (ej. se reencoló por error).
    - "continuar": el grafo quedó a mitad de camino (el proceso se cayó) -> None
      retoma desde el último checkpoint, sin repetir los nodos ya terminados.
    - "terminado": el grafo ya había terminado (se cayó justo antes de guardar el job).
    """
    snapshot = await grafo.aget_state(config)
    if not snapshot.values:
        return "nuevo", estado_inicial_api(job.query)
    if snapshot.interrupts:
        pendiente = snapshot.interrupts[0]
        decision = job.approval
        if decision is None or (decision.interrupt_id and decision.interrupt_id != pendiente.id):
            return "esperando", None
        return "reanudar", Command(resume=decision.model_dump(mode="json"))
    if snapshot.next:
        return "continuar", None
    return "terminado", None


async def _ejecutar_tramo(job: JobRecord, serv: Servicios, worker: str) -> None:
    """Corre el grafo hasta la próxima pausa o hasta el final, y guarda el resultado.

    `job.run` es el span RAÍZ de la traza: todo lo de adentro (nodos, LLM,
    herramientas, escrituras en Redis) cuelga de él. Cada tramo es una traza;
    las dos trazas de un job con HITL se unen en Phoenix por session.id = job_id.
    """
    store, api, settings = serv.store, serv.api, serv.settings
    uso = UsageMetadataCallbackHandler()  # tokens reales por modelo, de TODAS las llamadas al LLM
    config = {
        "configurable": {"thread_id": job.job_id},  # thread_id = job_id: el hilo persistido en Redis
        "recursion_limit": settings.recursion_limit + 10,  # + nodos de costo/HITL (el supervisor tiene sus propios límites)
        "callbacks": [uso],
        "metadata": {"job_id": job.job_id, "intento": job.attempts},
        "run_name": "orquestador",
    }
    metadata = {"job_id": job.job_id, "intento": job.attempts, "hubo_hitl": job.approval is not None, "worker": worker}

    with contexto_job(job.job_id, metadata), \
            tracer().start_as_current_span("job.run", attributes=atributos_job(job.job_id, metadata)) as span:
        await store.actualizar(job.job_id, trace_id=trace_id_actual())
        try:
            # asyncio.timeout corta el tramo completo (LLM colgado, red lenta...).
            async with asyncio.timeout(api.job_timeout_seconds):
                modo, entrada = await _preparar_entrada(serv.grafo, config, job)
                span.set_attribute("job.modo", modo)
                if modo == "reanudar":
                    span.add_event("hitl.reanudacion", {"approved": job.approval.approved,
                                                        "approver": job.approval.approver,
                                                        "fase": job.approval.fase or ""})
                if modo in ("nuevo", "reanudar", "continuar"):
                    async for chunk in serv.grafo.astream(entrada, config, stream_mode="updates"):
                        for nodo in chunk:
                            if nodo != "__interrupt__":
                                span.add_event("nodo", {"nombre": nodo})
                snapshot = await serv.grafo.aget_state(config)
        except Exception as exc:
            marcar_error(span, exc)
            span.set_attribute("job.status", JobStatus.FAILED.value)
            await _marcar_fallido(serv, job, exc, sumar_uso(job.usage, uso.usage_metadata))
            return

        valores = snapshot.values
        usage = sumar_uso(job.usage, uso.usage_metadata)
        usage.costo_previo_estimado_usd = valores.get("costo_estimado_usd")
        span.set_attribute("job.costo_estimado_usd", usage.costo_estimado_usd)

        if snapshot.interrupts:
            pendiente = snapshot.interrupts[0]
            payload = {**pendiente.value, "interrupt_id": pendiente.id}
            span.add_event("hitl.pausa", {"fase": payload.get("fase", ""), "motivo": payload.get("motivo", "")})
            span.set_attribute("job.status", JobStatus.AWAITING_APPROVAL.value)
            await store.transicionar(job.job_id, JobStatus.AWAITING_APPROVAL, pending_approval=payload, usage=usage)
            logger.info("Job %s en espera de aprobación (%s)", job.job_id, payload.get("motivo"))
            return
        if snapshot.next:  # no debería pasar: el grafo se detuvo sin pausa ni final
            exc = RuntimeError(f"El grafo se detuvo antes de terminar (siguiente: {snapshot.next}).")
            marcar_error(span, exc)
            await _marcar_fallido(serv, job, exc, usage)
            return
        estado = JobStatus.REJECTED if valores.get("rechazada") else JobStatus.DONE
        span.set_attribute("job.status", estado.value)
        await store.transicionar(job.job_id, estado, result=resumen_resultado(valores), usage=usage, pending_approval=None)
        logger.info("Job %s terminó: %s (USD %.4f)", job.job_id, estado.value, usage.costo_estimado_usd)


async def _marcar_fallido(serv: Servicios, job: JobRecord, exc: BaseException, usage: Any = None) -> None:
    error = describir_fallo(exc, serv.api, serv.settings)
    logger.warning("Job %s FAILED: %s", job.job_id, error.mensaje)
    logger.debug("Detalle del error del job %s", job.job_id, exc_info=exc)
    campos = {"error": error, "pending_approval": None}
    if usage is not None:
        campos["usage"] = usage
    await serv.store.transicionar(job.job_id, JobStatus.FAILED, **campos)


async def procesar_job(job_id: str, serv: Servicios, worker: str) -> None:
    """Toma el lease del job, lo marca RUNNING y ejecuta un tramo. Nunca lanza
    (salvo CancelledError, que se propaga para permitir el apagado ordenado)."""
    store = serv.store
    # El lease dura más que el timeout: si el worker muere, vence solo.
    if not await store.tomar_lock(job_id, worker, serv.api.job_timeout_seconds + 60):
        logger.info("[%s] el job %s ya lo procesa otro worker", worker, job_id)
        return
    job: JobRecord | None = None
    try:
        job = await store.obtener(job_id)
        if job is None or job.status in ESTADOS_TERMINALES or job.status == JobStatus.AWAITING_APPROVAL:
            return  # expiró, ya terminó, o espera una decisión: nada que hacer
        job = await store.transicionar(job_id, JobStatus.RUNNING, desde={JobStatus.PENDING, JobStatus.RUNNING},
                                       attempts=job.attempts + 1)
        logger.info("[%s] job %s RUNNING (intento %d)", worker, job_id, job.attempts)
        await _ejecutar_tramo(job, serv, worker)
    except asyncio.CancelledError:
        # Apagado: el job queda RUNNING y la recuperación del próximo arranque lo reencola.
        logger.warning("[%s] job %s interrumpido por apagado; se retomará al reiniciar", worker, job_id)
        raise
    except Exception as exc:  # noqa: BLE001 - red de seguridad: incluso un fallo de Redis termina en FAILED
        logger.exception("[%s] error no controlado en el job %s", worker, job_id)
        if job is not None and job.status not in ESTADOS_TERMINALES:
            try:
                await _marcar_fallido(serv, job, exc)
            except Exception:  # noqa: BLE001 - si Redis está caído no hay dónde escribir
                logger.error("No se pudo marcar FAILED el job %s (¿Redis caído?)", job_id)
    finally:
        try:
            await store.liberar_lock(job_id, worker)
        except Exception:  # noqa: BLE001
            logger.debug("No se pudo liberar el lock de %s", job_id, exc_info=True)


@trazado("worker.recuperar_jobs")
async def recuperar_jobs(store: JobStore) -> list[str]:
    """Al arrancar: reencola los jobs que quedaron RUNNING por un reinicio.

    Si otro proceso vivo lo está procesando (tiene el lease), no se toca.
    """
    reencolados = []
    for job_id in await store.ids_en_estado(JobStatus.RUNNING):
        if await store.redis.exists(f"lock:job:{job_id}"):
            continue
        await store.encolar(job_id)
        reencolados.append(job_id)
    if reencolados:
        logger.warning("Recuperación: %d job(s) RUNNING reencolados: %s", len(reencolados), reencolados)
    return reencolados


# ---------------------------------------------------------------------------
# Pool de workers asyncio
# ---------------------------------------------------------------------------
class WorkerPool:
    def __init__(self, serv: Servicios, cantidad: int, prefijo: str = "worker"):
        self.serv = serv
        self.cantidad = cantidad
        self.prefijo = prefijo
        self._parar = asyncio.Event()
        self._tareas: list[asyncio.Task] = []

    @property
    def activos(self) -> int:
        return sum(1 for t in self._tareas if not t.done())

    def iniciar(self) -> None:
        self._tareas = [asyncio.create_task(self._bucle(f"{self.prefijo}-{i}"), name=f"{self.prefijo}-{i}")
                        for i in range(1, self.cantidad + 1)]
        logger.info("%d worker(s) iniciados", self.cantidad)

    async def detener(self, espera: float = 10.0) -> None:
        """Apagado ordenado: dejan de tomar jobs nuevos y se espera a los que están
        trabajando. Lo que no termine en `espera` segundos se cancela (y se
        retomará desde su último checkpoint al reiniciar)."""
        self._parar.set()
        if not self._tareas:
            return
        _, pendientes = await asyncio.wait(self._tareas, timeout=espera)
        for tarea in pendientes:
            tarea.cancel()
        await asyncio.gather(*self._tareas, return_exceptions=True)
        logger.info("Workers detenidos")

    async def _bucle(self, nombre: str) -> None:
        espera_error = 1.0
        while not self._parar.is_set():
            try:
                job_id = await self.serv.store.desencolar(timeout=1)
                espera_error = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - Redis caído: se reintenta con backoff, sin morir
                logger.warning("[%s] no se pudo leer la cola (%s); reintento en %.0f s", nombre, type(exc).__name__, espera_error)
                await asyncio.sleep(espera_error)
                espera_error = min(espera_error * 2, 30)
                continue
            if job_id:
                await procesar_job(job_id, self.serv, nombre)


# ---------------------------------------------------------------------------
# Modo proceso separado: python -m app.worker
# ---------------------------------------------------------------------------
async def ejecutar_worker() -> None:
    api = get_api_settings()
    observabilidad = await init_observability(api)
    serv = await crear_servicios(api)
    serv.observabilidad = observabilidad
    await recuperar_jobs(serv.store)
    pool = WorkerPool(serv, max(1, api.worker_concurrency), prefijo=f"worker-{os.getpid()}")
    pool.iniciar()
    parar = asyncio.Event()
    for senal in (signal.SIGINT, signal.SIGTERM):
        try:
            asyncio.get_running_loop().add_signal_handler(senal, parar.set)
        except (NotImplementedError, RuntimeError):
            pass  # Windows: Ctrl+C llega como KeyboardInterrupt y cancela esta tarea
    try:
        await parar.wait()
    finally:
        await pool.detener(api.shutdown_grace_seconds)
        await serv.cerrar()
        observabilidad.apagar()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(ejecutar_worker())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
