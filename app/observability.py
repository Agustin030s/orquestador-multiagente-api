"""Observabilidad: trazas (Phoenix por defecto, LangSmith opcional) y costo.

Qué se traza:
- Automático (OpenInference, LangChainInstrumentor): cada nodo del grafo
  (supervisor, investigador...), cada llamada al LLM (con modelo y tokens) y
  cada herramienta. Phoenix calcula el COSTO de cada span LLM a partir de
  `llm.model_name` + `llm.token_count.prompt/completion`, y lo suma por traza
  y por sesión.
- Manual (este módulo): un span raíz `job.run` por tramo de ejecución, y spans
  propios en lo que la librería no ve: el worker, el job store, `is_critical`
  y la ejecución de la acción. Todos llevan `session.id = job_id`, así en
  Phoenix se filtran las trazas de un job (incluida la pausa y la reanudación).

Regla de oro: la observabilidad NUNCA tumba el servicio. Si Phoenix no está,
la API arranca igual y lo avisa en el log (y en /health).
"""
import functools
import inspect
import json
import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from app.schemas import Usage, UsoModelo
from config import ApiSettings

logger = logging.getLogger(__name__)

TRACER_NAME = "orquestador-api"


# ---------------------------------------------------------------------------
# Precios (USD por millón de tokens) para el costo PROPIO de cada job.
# Fuente: https://platform.claude.com/docs/en/about-claude/pricing (verificado el 18/12/2026).
# Haiku 5.5 cobra más si UN prompt supera 100.000 tokens (USD 0,50 / 2,50); el
# callback de uso solo da totales por modelo, así que se usa el precio base:
# nuestros prompts están muy por debajo de ese límite.
# ---------------------------------------------------------------------------
PRECIOS_USD_POR_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def precio_modelo(modelo: str) -> tuple[float, float] | None:
    """(input, output) por MTok. Acepta IDs con sufijo (ej. 'claude-haiku-5-5-20261101')."""
    candidatos = [k for k in PRECIOS_USD_POR_MTOK if modelo.startswith(k)]
    return PRECIOS_USD_POR_MTOK[max(candidatos, key=len)] if candidatos else None


def costo_tokens(modelo: str, input_tokens: int, output_tokens: int) -> float | None:
    precio = precio_modelo(modelo)
    if precio is None:
        return None
    return (input_tokens * precio[0] + output_tokens * precio[1]) / 1_000_000


def sumar_uso(acumulado: Usage, usage_metadata: dict[str, Any]) -> Usage:
    """Suma el uso de un tramo (UsageMetadataCallbackHandler.usage_metadata) al del job."""
    por_modelo = {k: v.model_copy() for k, v in acumulado.por_modelo.items()}
    for modelo, uso in (usage_metadata or {}).items():
        previo = por_modelo.get(modelo, UsoModelo())
        entrada = previo.input_tokens + int(uso.get("input_tokens") or 0)
        salida = previo.output_tokens + int(uso.get("output_tokens") or 0)
        costo = costo_tokens(modelo, entrada, salida)
        por_modelo[modelo] = UsoModelo(input_tokens=entrada, output_tokens=salida, total_tokens=entrada + salida,
                                       costo_usd=None if costo is None else round(costo, 6))
    total = sum(u.costo_usd or 0.0 for u in por_modelo.values())
    return acumulado.model_copy(update={"por_modelo": por_modelo, "costo_estimado_usd": round(total, 6)})


# ---------------------------------------------------------------------------
# Inicialización
# ---------------------------------------------------------------------------
@dataclass
class EstadoObservabilidad:
    backend: str
    activo: bool
    detalle: str
    proveedor: Any = None  # TracerProvider (para hacer flush al apagar)

    def apagar(self) -> None:
        """Envía los spans que quedaron en el buffer antes de cerrar el proceso."""
        if self.proveedor is not None:
            try:
                self.proveedor.shutdown()
            except Exception:  # noqa: BLE001 - apagar nunca debe fallar
                logger.debug("Error al cerrar el TracerProvider", exc_info=True)


async def phoenix_accesible(api: ApiSettings, timeout: float = 1.0) -> tuple[bool, str]:
    """¿Responde el servidor de Phoenix? (httpx ASYNC: no bloquea el event loop)."""
    import httpx

    url = f"{api.phoenix_collector_endpoint}/healthz"
    try:
        async with httpx.AsyncClient(timeout=timeout) as cliente:
            respuesta = await cliente.get(url)
        return respuesta.status_code < 500, f"{url} -> HTTP {respuesta.status_code}"
    except httpx.HTTPError as exc:
        return False, f"{url} no responde ({type(exc).__name__})"


async def init_observability(api: ApiSettings) -> EstadoObservabilidad:
    """Se llama UNA vez en el lifespan (y en python -m app.worker).

    Cualquier error se registra y se devuelve un estado "inactivo": la API sigue.
    """
    backend = api.observability_backend
    try:
        if backend == "phoenix":
            return await _init_phoenix(api)
        if backend == "langsmith":
            return _init_langsmith(api)
        return EstadoObservabilidad(backend, False, "observabilidad desactivada (OBSERVABILITY_BACKEND=none)")
    except Exception as exc:  # noqa: BLE001 - la observabilidad nunca tumba el servicio
        logger.warning("No se pudo activar la observabilidad (%s): %s. La API sigue sin trazas.", backend, exc)
        return EstadoObservabilidad(backend, False, f"error al inicializar: {type(exc).__name__}")


async def _init_phoenix(api: ApiSettings) -> EstadoObservabilidad:
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from phoenix.otel import register

    accesible, detalle = await phoenix_accesible(api)
    if not accesible:
        # Se registra igual: si Phoenix se levanta después, las trazas empiezan a llegar.
        logger.warning("Phoenix no está accesible (%s). La API arranca igual; las trazas se pierden "
                       "hasta que Phoenix responda.", detalle)

    proveedor = register(
        # Endpoint con ruta => OTLP sobre HTTP (puerto 6006). Sin ruta, register()
        # asumiría gRPC (puerto 4317), que no siempre está expuesto.
        endpoint=f"{api.phoenix_collector_endpoint}/v1/traces",
        protocol="http/protobuf",
        project_name=api.phoenix_project_name,
        # BatchSpanProcessor: los spans se envían en segundo plano, por lotes. Con
        # SimpleSpanProcessor cada span haría un POST síncrono en el camino de la petición.
        batch=True,
        verbose=False,
    )
    # Nodos de LangGraph, llamadas a LLM (modelo + tokens => costo) y herramientas.
    LangChainInstrumentor().instrument(tracer_provider=proveedor)
    if api.instrument_anthropic_sdk:
        # OJO: ChatAnthropic llama al SDK de Anthropic, así que cada llamada queda DOS
        # veces como span LLM con tokens (LangChain + SDK) y Phoenix duplica el costo
        # de la traza. Por eso viene apagado; activarlo sirve para ver la petición HTTP cruda.
        from openinference.instrumentation.anthropic import AnthropicInstrumentor

        AnthropicInstrumentor().instrument(tracer_provider=proveedor)
    else:
        # El SDK de Anthropic (>= 2.2x) trae instrumentación OpenTelemetry PROPIA y
        # encendida por defecto: con un TracerProvider global emite un span
        # "anthropic.messages.create" con tokens por llamada, y Phoenix duplicaba el
        # costo (verificado en la primera corrida real). Se lee al crear cada cliente,
        # por eso se fija acá, antes de crear los LLMs. setdefault: el .env manda.
        os.environ.setdefault("ANTHROPIC_OPEN_TELEMETRY", "false")
    logger.info("Trazas -> Phoenix %s (proyecto '%s')", api.phoenix_collector_endpoint, api.phoenix_project_name)
    return EstadoObservabilidad("phoenix", True, f"proyecto '{api.phoenix_project_name}'; {detalle}", proveedor)


def _init_langsmith(api: ApiSettings) -> EstadoObservabilidad:
    # LangSmith no necesita instrumentors: LangChain/LangGraph envían las trazas
    # solos cuando ven estas variables. La key se lee del entorno (nunca se loguea).
    if not os.environ.get("LANGSMITH_API_KEY", "").strip():
        logger.warning("OBSERVABILITY_BACKEND=langsmith pero falta LANGSMITH_API_KEY: sin trazas.")
        return EstadoObservabilidad("langsmith", False, "falta LANGSMITH_API_KEY")
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", api.phoenix_project_name)
    return EstadoObservabilidad("langsmith", True, f"proyecto '{os.environ['LANGSMITH_PROJECT']}'")


# ---------------------------------------------------------------------------
# Spans propios
# ---------------------------------------------------------------------------
def tracer() -> trace.Tracer:
    # Si no se inicializó ningún backend, OpenTelemetry devuelve un tracer "no-op":
    # el código instrumentado funciona igual (útil en los tests).
    return trace.get_tracer(TRACER_NAME)


def _hay_traza_activa() -> bool:
    return trace.get_current_span().get_span_context().is_valid


def trazado(nombre: str | None = None, *, solo_con_padre: bool = False) -> Callable:
    """Decorador: envuelve la función (sync o async) en un span.

    start_as_current_span ya registra la excepción y marca el span en ERROR si
    la función lanza: no hace falta repetirlo en cada función.

    solo_con_padre=True: el span se crea solo DENTRO de una traza existente (ej.
    las escrituras del job store durante `job.run`). Fuera de una traza (un GET
    /tasks, el polling) no se crea nada: si no, Phoenix se llenaría de trazas
    sueltas de una sola operación de Redis y no se encontrarían las de los jobs.
    """
    def decorador(funcion: Callable) -> Callable:
        nombre_span = nombre or funcion.__qualname__
        if inspect.iscoroutinefunction(funcion):
            @functools.wraps(funcion)
            async def envoltura_async(*args: Any, **kwargs: Any) -> Any:
                if solo_con_padre and not _hay_traza_activa():
                    return await funcion(*args, **kwargs)
                with tracer().start_as_current_span(nombre_span):
                    return await funcion(*args, **kwargs)
            return envoltura_async

        @functools.wraps(funcion)
        def envoltura(*args: Any, **kwargs: Any) -> Any:
            if solo_con_padre and not _hay_traza_activa():
                return funcion(*args, **kwargs)
            with tracer().start_as_current_span(nombre_span):
                return funcion(*args, **kwargs)
        return envoltura
    return decorador


def marcar_error(span: trace.Span, exc: BaseException) -> None:
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"[:300]))


def trace_id_actual() -> str | None:
    """ID (hex) de la traza activa, para guardarlo en el JobRecord."""
    contexto = trace.get_current_span().get_span_context()
    return format(contexto.trace_id, "032x") if contexto.is_valid else None


@contextmanager
def contexto_job(job_id: str, metadata: dict[str, Any]) -> Iterator[None]:
    """Propaga session.id y metadatos a TODOS los spans que se creen adentro
    (los de OpenInference incluidos). Se apoya en contextvars: cada worker es una
    tarea asyncio distinta, así que dos jobs en paralelo no se mezclan."""
    try:
        from openinference.instrumentation import using_attributes
    except ImportError:  # pragma: no cover - sin openinference no hay atributos de contexto
        cm = nullcontext()
    else:
        cm = using_attributes(session_id=job_id, metadata=metadata)
    with cm:
        yield


def atributos_job(job_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Atributos para nuestros spans propios (OpenInference usa estas claves)."""
    return {"session.id": job_id, "metadata": json.dumps(metadata, ensure_ascii=False, default=str)}
