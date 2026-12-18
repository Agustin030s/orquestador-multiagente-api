"""Formato único de respuesta de TODAS las herramientas.

{"ok": bool, "data": ..., "error": str | None, "sugerencia": str | None}

Una herramienta nunca lanza una excepción hacia el grafo: si algo falla,
devuelve ok=False con un error legible y una sugerencia. El LLM puede leer
eso y corregir el rumbo (otra consulta, otro proveedor...) en vez de que se
corte toda la ejecución.
"""
import functools
import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


def ok(data: Any) -> dict[str, Any]:
    return {"ok": True, "data": data, "error": None, "sugerencia": None}


def fallo(error: str, sugerencia: str | None = None) -> dict[str, Any]:
    return {"ok": False, "data": None, "error": error, "sugerencia": sugerencia}


def segura(func: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Red de seguridad: cualquier excepción inesperada se convierte en fallo()."""

    @functools.wraps(func)
    def envoltura(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - es justamente el objetivo
            logger.warning("Error en la herramienta %s: %s", func.__name__, exc)
            logger.debug("Detalle", exc_info=True)
            return fallo(f"{type(exc).__name__}: {exc}", "Revisá los argumentos o probá otra herramienta.")

    return envoltura


def con_version_async(herramienta: Any) -> Any:
    """Agrega a una herramienta síncrona una versión async que corre en un hilo.

    Por qué: en la API, los workers comparten el event loop con FastAPI. Una
    herramienta que hace E/S bloqueante (Chroma, el cliente de Voyage, leer un
    archivo, la red de Tavily) congelaría TODAS las peticiones mientras corre.
    Con `asyncio.to_thread` el trabajo bloqueante va a un hilo y el loop sigue
    atendiendo. LangChain ya hacía algo parecido por defecto, pero lo dejamos
    EXPLÍCITO: no depende de un detalle interno de la librería y se ve en el código.

    La versión síncrona se conserva: el CLI del M6 y los tests la siguen usando.
    """
    import asyncio

    funcion = herramienta.func

    async def en_hilo(**kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(funcion, **kwargs)

    herramienta.coroutine = en_hilo
    return herramienta
