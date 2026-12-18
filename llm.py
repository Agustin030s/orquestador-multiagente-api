"""Fábrica de LLM: Anthropic (Claude) por defecto, OpenAI como alternativa opcional.

Cada rol del sistema recibe el modelo adecuado a su tarea:
- supervisor y sintetizador -> SUPERVISOR_MODEL (Sonnet): razonar y redactar.
- investigador, analista y juez -> SPECIALIST_MODEL (Haiku): tareas acotadas.
"""
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from config import Settings, get_settings

logger = logging.getLogger(__name__)


class ConfigError(RuntimeError):
    """Falta una API key, un paquete o un índice: no se arregla reintentando."""


def _exigir_key(variable: str) -> None:
    # Solo se comprueba que exista: el valor nunca se imprime ni se registra.
    if not os.environ.get(variable, "").split("#")[0].strip():
        raise ConfigError(f"Falta {variable} en el .env (copiá .env.example a .env y completala).")


def _crear_anthropic(modelo: str, settings: Settings) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    _exigir_key("ANTHROPIC_API_KEY")
    # SIN temperature: los modelos actuales de Anthropic la rechazan (error 400).
    # max_tokens es obligatorio en la API de Anthropic.
    return ChatAnthropic(model=modelo, max_tokens=settings.max_tokens, max_retries=2)


def _crear_openai(modelo: str, settings: Settings) -> BaseChatModel:
    # Import diferido: langchain-openai es opcional. El proyecto nunca depende de él.
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ConfigError("LLM_PROVIDER=openai requiere: pip install langchain-openai") from exc
    _exigir_key("OPENAI_API_KEY")
    return ChatOpenAI(model=modelo, max_tokens=settings.max_tokens, max_retries=2)


# Registro proveedor -> constructor: sumar un proveedor es sumar una línea.
PROVEEDORES: dict[str, Callable[[str, Settings], BaseChatModel]] = {
    "anthropic": _crear_anthropic,
    "openai": _crear_openai,
}


def crear_llm(rol: str, settings: Settings | None = None) -> BaseChatModel:
    """Crea el LLM de un rol: 'supervisor' (Sonnet) o 'especialista' (Haiku)."""
    settings = settings or get_settings()
    constructor = PROVEEDORES.get(settings.llm_provider)
    if constructor is None:
        raise ConfigError(f"LLM_PROVIDER desconocido: '{settings.llm_provider}'. Opciones: {', '.join(PROVEEDORES)}.")
    modelo = settings.modelos[rol]
    logger.info("LLM %s: %s/%s", rol, settings.llm_provider, modelo)
    return constructor(modelo, settings)


def salida_estructurada(llm: BaseChatModel, schema: type, settings: Settings | None = None) -> Runnable[Any, Any]:
    """LLM que devuelve una instancia de `schema` (Pydantic) en vez de texto.

    Con Claude se usa method="json_schema" (salida estructurada nativa): el
    método por defecto fuerza una llamada a herramienta, y los modelos actuales
    no lo soportan.
    """
    settings = settings or get_settings()
    if settings.llm_provider == "anthropic":
        return llm.with_structured_output(schema, method="json_schema")
    return llm.with_structured_output(schema)


@dataclass
class LLMs:
    """Los modelos de cada rol. Se inyectan en build_graph (en los tests, simulados)."""

    supervisor: Any
    investigador: Any
    analista: Any
    sintetizador: Any
    juez: Any

    @classmethod
    def por_defecto(cls, settings: Settings | None = None) -> "LLMs":
        settings = settings or get_settings()
        sonnet = crear_llm("supervisor", settings)
        haiku = crear_llm("especialista", settings)
        return cls(supervisor=sonnet, investigador=haiku, analista=haiku, sintetizador=sonnet, juez=haiku)

    @classmethod
    def vacios(cls) -> "LLMs":
        """Sin modelos: solo para dibujar el grafo (scripts/export_graph.py) sin API keys."""
        return cls(None, None, None, None, None)


def describir_error(exc: BaseException) -> str:
    """Traduce un error del proveedor a un mensaje claro, sin traceback ni secretos."""
    if isinstance(exc, ConfigError):
        return str(exc)
    estado = getattr(exc, "status_code", None)
    if estado == 401:
        return "La API key es inválida o no tiene permisos. Revisá ANTHROPIC_API_KEY (o VOYAGE_API_KEY) en el .env."
    if estado == 404:
        return "El modelo configurado no existe. Revisá SUPERVISOR_MODEL / SPECIALIST_MODEL en el .env."
    if estado == 429:
        return "Se superó el límite de peticiones del proveedor (rate limit). Probá en unos minutos."
    if isinstance(estado, int) and estado >= 500:
        return f"El proveedor respondió con un error {estado}. Probá más tarde."
    nombre = type(exc).__name__
    if "Authentication" in nombre:
        return "La API key es inválida. Revisá el .env."
    if "Connection" in nombre or "Timeout" in nombre:
        return "No se pudo conectar con el proveedor (red o timeout)."
    return f"Error inesperado ({nombre}). El detalle quedó en el log."
