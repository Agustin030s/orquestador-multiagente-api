"""Grafo de la API: el orquestador del M6 + control de costo + HITL, con checkpoints en Redis.

    START -> estimar_costo ─┬─(crítico)─> aprobacion_humana ─┬─(aprobó)──> supervisor
                            └──────────────> supervisor       └─(rechazó)─> END
    supervisor <-> investigador / analista / sintetizador / validador   (igual que en el M6)
    supervisor ─(FINALIZAR)─> proponer_accion ─┬─(crítico)─> aprobacion_humana ─┬─(aprobó y hay acción)─> ejecutar_accion -> END
                                               └─> END                          └─> END

Los nodos del M6 se reutilizan TAL CUAL (imports absolutos desde la raíz del
proyecto: `graph` es el grafo del M6, `app.graph` es este módulo).
"""
import operator
from typing import Annotated, Any, Literal

from langgraph.graph import END, START, StateGraph

from agents.analyst_agent import crear_nodo_analista
from agents.research_agent import crear_nodo_investigador
from agents.supervisor_agent import crear_nodo_supervisor
from agents.synthesizer_agent import crear_nodo_sintetizador
from agents.validator_agent import crear_nodo_validador
from app.hitl import (
    FASE_PRESUPUESTO, crear_herramienta_renegociacion, crear_nodo_aprobacion, crear_nodo_ejecutar_accion,
    crear_nodo_estimar_costo, crear_nodo_proponer_accion, fase_actual, is_critical, ultima_aprobacion,
)
from config import ApiSettings, Settings
from graph import route_from_supervisor
from llm import LLMs
from state import OrchestratorState, estado_inicial

# Artefactos Pydantic del estado: son los ÚNICOS tipos propios que el checkpointer
# puede reconstruir (allowlist). Cualquier otro tipo en un checkpoint se ignora.
TIPOS_ESTADO = ("Contribution", "DatosClausula", "ResearchFinding", "AnalysisResult", "ValidationReport", "SupervisorDecision")


class ApiState(OrchestratorState):
    """Estado del M6 + lo que agrega la API. Los campos nuevos son dicts simples
    (JSON puro): se guardan en Redis sin registrar tipos extra."""

    costo_estimado_usd: float | None
    estimacion_costo: dict[str, Any] | None
    accion_propuesta: dict[str, Any] | None
    aprobaciones: Annotated[list[dict[str, Any]], operator.add]  # registro de solo agregado (auditoría)
    rechazada: bool
    accion_ejecutada: dict[str, Any] | None


def estado_inicial_api(task: str) -> dict[str, Any]:
    return {
        **estado_inicial(task),
        "costo_estimado_usd": None,
        "estimacion_costo": None,
        "accion_propuesta": None,
        "aprobaciones": [],
        "rechazada": False,
        "accion_ejecutada": None,
    }


# ---------------------------------------------------------------------------
# Checkpointer en Redis
# ---------------------------------------------------------------------------
def serializador_redis() -> Any:
    """El serializador por defecto de AsyncRedisSaver es JSON y, por seguridad, NO
    reconstruye clases que no conoce: nuestros ResearchFinding volverían como dict
    y el código del M6 (f.datos, c.agent...) fallaría al reanudar un job. Se los
    registra explícitamente (mismo criterio que crear_checkpointer() del M6)."""
    from langgraph.checkpoint.redis.jsonplus_redis import JsonPlusRedisSerializer

    return JsonPlusRedisSerializer(allowed_json_modules=[("state", t) for t in TIPOS_ESTADO])


async def crear_checkpointer_redis(api: ApiSettings) -> Any:
    """AsyncRedisSaver: se crea UNA vez (en el lifespan) y lo comparten todos los workers.

    - Necesita Redis con RedisJSON y RediSearch (Redis 8, o redis/redis-stack-server).
    - asetup() crea los índices de búsqueda (idempotente: si existen, no hace nada).
    - TTL: los checkpoints vencen con el mismo plazo que el job (en MINUTOS);
      refresh_on_read renueva el plazo cada vez que se lee (ej. al reanudar tras el HITL).
    """
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    saver = AsyncRedisSaver(
        redis_url=api.redis_url,
        ttl={"default_ttl": api.checkpoint_ttl_minutes, "refresh_on_read": True},
    )
    saver.serde = serializador_redis()
    await saver.asetup()
    return saver


async def cerrar_checkpointer(saver: Any) -> None:
    if hasattr(saver, "__aexit__"):
        await saver.__aexit__(None, None, None)


# ---------------------------------------------------------------------------
# Ruteo (determinista: la regla de aprobación vive en el código)
# ---------------------------------------------------------------------------
def crear_rutas(api: ApiSettings):
    def tras_estimacion(state: dict) -> Literal["aprobacion_humana", "supervisor"]:
        return "aprobacion_humana" if is_critical(state, api)[0] else "supervisor"

    def desde_supervisor(state: dict) -> str:
        # Igual que en el M6, salvo que FINALIZAR ya no es END: SIEMPRE pasa por
        # proponer_accion. El supervisor no tiene forma de saltearse el control.
        destino = route_from_supervisor(state)
        return "proponer_accion" if destino == END else destino

    def tras_proponer(state: dict) -> str:
        return "aprobacion_humana" if is_critical(state, api)[0] else END

    def tras_aprobacion(state: dict) -> str:
        fase = fase_actual(state)
        decision = ultima_aprobacion(state, fase)  # la decisión de ESTA fase, no la de otra
        if decision is None:  # no era crítica: flujo normal
            return "supervisor" if fase == FASE_PRESUPUESTO else END
        if not decision["approved"]:
            return END  # rechazada: termina (el worker la marca REJECTED)
        if fase == FASE_PRESUPUESTO:
            return "supervisor"
        return "ejecutar_accion" if state.get("accion_propuesta") else END

    return tras_estimacion, desde_supervisor, tras_proponer, tras_aprobacion


def build_api_graph(checkpointer: Any, llms: LLMs, settings: Settings, api: ApiSettings, redis: Any):
    """Compila el grafo de la API. Todo se inyecta (checkpointer, LLMs, Redis del
    outbox) para poder testearlo con MemorySaver, LLMs simulados y fakeredis."""
    tras_estimacion, desde_supervisor, tras_proponer, tras_aprobacion = crear_rutas(api)
    herramienta = crear_herramienta_renegociacion(redis, api.outbox_key)

    g = StateGraph(ApiState)
    g.add_node("estimar_costo", crear_nodo_estimar_costo(settings))
    g.add_node("supervisor", crear_nodo_supervisor(llms.supervisor, settings))
    g.add_node("investigador", crear_nodo_investigador(llms.investigador, settings))
    g.add_node("analista", crear_nodo_analista(llms.analista, settings))
    g.add_node("sintetizador", crear_nodo_sintetizador(llms.sintetizador, settings))
    g.add_node("validador", crear_nodo_validador(llms.juez, settings))
    g.add_node("proponer_accion", crear_nodo_proponer_accion())
    g.add_node("aprobacion_humana", crear_nodo_aprobacion(api))
    g.add_node("ejecutar_accion", crear_nodo_ejecutar_accion(herramienta))

    g.add_edge(START, "estimar_costo")
    g.add_conditional_edges("estimar_costo", tras_estimacion,
                            {"aprobacion_humana": "aprobacion_humana", "supervisor": "supervisor"})
    g.add_conditional_edges("supervisor", desde_supervisor, {
        "investigador": "investigador", "analista": "analista", "sintetizador": "sintetizador",
        "validador": "validador", "proponer_accion": "proponer_accion",
    })
    for nodo in ("investigador", "analista", "sintetizador", "validador"):
        g.add_edge(nodo, "supervisor")
    g.add_conditional_edges("proponer_accion", tras_proponer, {"aprobacion_humana": "aprobacion_humana", END: END})
    g.add_conditional_edges("aprobacion_humana", tras_aprobacion,
                            {"supervisor": "supervisor", "ejecutar_accion": "ejecutar_accion", END: END})
    g.add_edge("ejecutar_accion", END)
    return g.compile(checkpointer=checkpointer)
