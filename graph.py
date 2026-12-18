"""Construcción del grafo: topología jerárquica con supervisor.

            ┌──────────────► investigador ─┐
            │ ┌────────────► analista ─────┤
 START ─► supervisor ──────► sintetizador ─┼──► (vuelven al supervisor)
            │ └────────────► validador ────┘
            └──────────────► END

El supervisor es el ÚNICO que decide el flujo (arista condicional). Todos los
especialistas y el validador vuelven a él: nadie se comunica directamente con
otro agente, solo a través del estado compartido.
"""
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from agents.analyst_agent import crear_nodo_analista
from agents.research_agent import crear_nodo_investigador
from agents.synthesizer_agent import crear_nodo_sintetizador
from config import Settings, get_settings
from llm import LLMs
from state import OrchestratorState
from agents.supervisor_agent import crear_nodo_supervisor
from agents.validator_agent import crear_nodo_validador

Destino = Literal["investigador", "analista", "sintetizador", "validador", "__end__"]


def route_from_supervisor(state: OrchestratorState) -> Destino:
    """Función de ruteo de la arista condicional: traduce la decisión del supervisor
    a un nodo. FINALIZAR (o una decisión ausente) termina el grafo."""
    destino = state.get("next_agent")
    if destino in (None, "FINALIZAR"):
        return END
    return destino


def crear_checkpointer() -> MemorySaver:
    """Checkpointer en memoria (por thread_id) que sabe (de)serializar nuestros
    artefactos Pydantic. Registrarlos explícitamente evita que LangGraph
    reconstruya tipos arbitrarios desde un checkpoint (y su advertencia).
    Para retomar entre procesos, cambiar por SqliteSaver (langgraph-checkpoint-sqlite)."""
    tipos = ["Contribution", "DatosClausula", "ResearchFinding", "AnalysisResult", "ValidationReport", "SupervisorDecision"]
    serde = JsonPlusSerializer(allowed_msgpack_modules=[("state", t) for t in tipos])
    return MemorySaver(serde=serde)


def build_graph(checkpointer: Any = None, llms: LLMs | None = None, settings: Settings | None = None):
    """Compila el grafo. `llms` y `settings` se inyectan para poder testear con
    modelos simulados; `checkpointer` (MemorySaver, SQLite...) permite retomar
    una consulta por thread_id."""
    settings = settings or get_settings()
    llms = llms or LLMs.por_defecto(settings)

    grafo = StateGraph(OrchestratorState)
    grafo.add_node("supervisor", crear_nodo_supervisor(llms.supervisor, settings))
    grafo.add_node("investigador", crear_nodo_investigador(llms.investigador, settings))
    grafo.add_node("analista", crear_nodo_analista(llms.analista, settings))
    grafo.add_node("sintetizador", crear_nodo_sintetizador(llms.sintetizador, settings))
    grafo.add_node("validador", crear_nodo_validador(llms.juez, settings))

    grafo.add_edge(START, "supervisor")
    grafo.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        # path_map explícito: documenta TODOS los destinos posibles y permite dibujar el grafo.
        {
            "investigador": "investigador",
            "analista": "analista",
            "sintetizador": "sintetizador",
            "validador": "validador",
            END: END,
        },
    )
    for nodo in ("investigador", "analista", "sintetizador", "validador"):
        grafo.add_edge(nodo, "supervisor")

    return grafo.compile(checkpointer=checkpointer)
