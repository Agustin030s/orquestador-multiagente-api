"""Piezas comunes de los especialistas ReAct (Investigador y Analista).

Patrón de cada especialista en dos fases:
1. Bucle ReAct con SUS herramientas (razonar -> llamar herramienta -> observar).
2. Extracción estructurada: con los resultados de las herramientas se pide al
   LLM un objeto Pydantic (findings o resultados). Después el código verifica
   ese objeto contra lo que devolvieron las herramientas (grounding): lo que no
   aparece en una observación real se descarta.
"""
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

logger = logging.getLogger(__name__)

# API vigente: en LangChain 1.x `langchain.agents.create_agent` reemplaza a
# `langgraph.prebuilt.create_react_agent` (deprecado, es el que menciona la
# consigna). Ambos arman el MISMO bucle ReAct: nodo "model" que decide y nodo
# "tools" que ejecuta, hasta que el modelo responde sin pedir herramientas.
# Si `langchain` no está instalado se usa el equivalente de langgraph.
try:
    from langchain.agents import create_agent as _create_agent

    def crear_agente_react(model: Any, tools: list, system_prompt: str) -> Any:
        return _create_agent(model, tools, system_prompt=system_prompt)

    API_REACT = "langchain.agents.create_agent"
except ImportError:  # pragma: no cover - depende del entorno
    import warnings

    from langgraph.prebuilt import create_react_agent as _create_react_agent

    def crear_agente_react(model: Any, tools: list, system_prompt: str) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _create_react_agent(model, tools, prompt=system_prompt)

    API_REACT = "langgraph.prebuilt.create_react_agent (fallback: falta el paquete langchain)"


@dataclass
class EjecucionReAct:
    """Lo que dejó el bucle ReAct de un especialista."""

    mensajes: list[BaseMessage] = field(default_factory=list)
    herramientas: list[dict[str, Any]] = field(default_factory=list)  # nombre, args, ok
    observaciones: list[dict[str, Any]] = field(default_factory=list)  # nombre, args, salida (dict)
    pasos: int = 0  # llamadas al LLM dentro del bucle
    cortado: bool = False  # se alcanzó el límite de pasos internos

    @property
    def texto_final(self) -> str:
        ultimo = next((m for m in reversed(self.mensajes) if isinstance(m, AIMessage)), None)
        return ultimo.text if ultimo else ""


def _parsear(contenido: Any) -> Any:
    if isinstance(contenido, (dict, list)):
        return contenido
    try:
        return json.loads(contenido)
    except (TypeError, json.JSONDecodeError):
        return {"ok": None, "texto": str(contenido)}


def resumir_mensajes(mensajes: list[BaseMessage]) -> EjecucionReAct:
    ejecucion = EjecucionReAct(mensajes=mensajes)
    llamadas: dict[str, tuple[str, dict]] = {}
    for m in mensajes:
        if isinstance(m, AIMessage):
            ejecucion.pasos += 1
            for tc in m.tool_calls:
                llamadas[tc["id"]] = (tc["name"], tc["args"])
        elif isinstance(m, ToolMessage):
            nombre, args = llamadas.get(m.tool_call_id, (m.name or "?", {}))
            salida = _parsear(m.content)
            ok = salida.get("ok") if isinstance(salida, dict) else None
            ejecucion.herramientas.append({"nombre": nombre, "args": args, "ok": ok})
            ejecucion.observaciones.append({"nombre": nombre, "args": args, "salida": salida})
    return ejecucion


async def ejecutar_react(agente: Any, contexto: str, max_pasos: int) -> EjecucionReAct:
    """Corre el bucle ReAct con un techo de pasos internos.

    Cada "paso" es una llamada al LLM + la ejecución de sus herramientas
    (2 supersteps del subgrafo), de ahí recursion_limit = 2 * max_pasos + 1.
    Si se alcanza el techo, NO se pierde lo hecho: se usa el último estado.
    """
    ultimo: dict[str, Any] = {"messages": [HumanMessage(content=contexto)]}
    cortado = False
    try:
        async for valores in agente.astream(
            {"messages": [HumanMessage(content=contexto)]},
            config={"recursion_limit": 2 * max_pasos + 1},
            stream_mode="values",
        ):
            ultimo = valores
    except GraphRecursionError:
        cortado = True
        logger.warning("El especialista alcanzó su límite de %d pasos internos.", max_pasos)
    ejecucion = resumir_mensajes(ultimo.get("messages", []))
    ejecucion.cortado = cortado
    return ejecucion


def observaciones_como_texto(ejecucion: EjecucionReAct, max_chars: int = 60_000) -> str:
    """Resultados de herramientas en texto legible para la fase de extracción."""
    bloques = [
        f"### {o['nombre']}({json.dumps(o['args'], ensure_ascii=False)})\n"
        f"{json.dumps(o['salida'], ensure_ascii=False, indent=1)}"
        for o in ejecucion.observaciones
    ]
    texto = "\n\n".join(bloques) or "(no se llamó a ninguna herramienta)"
    return texto[:max_chars]


# ---------------------------------------------------------------------------
# Grounding: ¿lo que dice el LLM está en lo que devolvieron las herramientas?
# ---------------------------------------------------------------------------
def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKC", texto).lower()
    texto = re.sub(r"[*_`\"“”‘’«»]", "", texto)
    return re.sub(r"\s+", " ", texto).strip(" .;:")


def textos_de(valor: Any) -> list[str]:
    """Todos los strings dentro de una estructura JSON (recursivo)."""
    if isinstance(valor, str):
        return [valor]
    if isinstance(valor, dict):
        return [t for v in valor.values() for t in textos_de(v)]
    if isinstance(valor, list):
        return [t for v in valor for t in textos_de(v)]
    return []


def numeros_de(valor: Any) -> list[float]:
    """Todos los números dentro de una estructura JSON (recursivo)."""
    if isinstance(valor, bool):
        return []
    if isinstance(valor, (int, float)):
        return [float(valor)]
    if isinstance(valor, dict):
        return [n for v in valor.values() for n in numeros_de(v)]
    if isinstance(valor, list):
        return [n for v in valor for n in numeros_de(v)]
    return []


def cita_verificada(cita: str, corpus_normalizado: str) -> bool:
    """La cita debe aparecer LITERALMENTE (normalizada) en alguna observación.

    Se aceptan citas con elipsis ("...") si cada tramo aparece por separado.
    """
    tramos = [normalizar(t) for t in re.split(r"\.\.\.|…", cita)]
    tramos = [t for t in tramos if t]
    return bool(tramos) and all(len(t) >= 12 and t in corpus_normalizado for t in tramos)


async def extraer(llm: Any, schema: type, mensajes: list[BaseMessage], settings: Any) -> tuple[Any, str | None]:
    """Fase 2: salida estructurada con UN reintento. Si falla dos veces devuelve
    (None, error): el nodo degrada a "sin resultados" en vez de tumbar el grafo,
    y el supervisor decide qué hacer con eso."""
    from llm import salida_estructurada

    error = None
    for intento in (1, 2):
        try:
            return await salida_estructurada(llm, schema, settings).ainvoke(mensajes), None
        except Exception as exc:  # noqa: BLE001 - salida mal formada o truncada
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
            logger.warning("Extracción %s falló (intento %d): %s", schema.__name__, intento, error)
    return None, error


def numero_respaldado(valor: float, numeros: list[float]) -> bool:
    return any(abs(valor - n) <= max(0.011, abs(n) * 0.0005) for n in numeros)
