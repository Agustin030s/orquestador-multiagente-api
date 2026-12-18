"""Acceso a la base vectorial (Chroma persistente + embeddings de Voyage AI).

Lo usan scripts/ingest.py (para escribir) y buscar_clausulas (para leer).
Centralizarlo garantiza que la ingesta y la consulta usen EL MISMO modelo de
embeddings: vectores de modelos distintos no son comparables entre sí.
"""
import os
import threading
from functools import lru_cache
from typing import Any

from config import Settings, get_settings
from llm import ConfigError, _exigir_key


def crear_embeddings(settings: Settings):
    # SIEMPRE Voyage AI (nunca embeddings de OpenAI). VoyageAIEmbeddings usa
    # input_type="document" en embed_documents (al indexar) e input_type="query"
    # en embed_query (al consultar): cada texto se codifica según su rol.
    # Voyage descarga su tokenizer de Hugging Face para contar tokens: se
    # silencia el aviso "unauthenticated requests" (no hace falta un HF_TOKEN).
    # Tiene que fijarse ANTES de importar (huggingface_hub lo lee al cargarse).
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    from langchain_voyageai import VoyageAIEmbeddings

    _exigir_key("VOYAGE_API_KEY")
    return VoyageAIEmbeddings(model=settings.embedding_model)


def crear_vectorstore(settings: Settings, *, crear: bool) -> Any:
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=crear_embeddings(settings),
        persist_directory=str(settings.chroma_dir),
        # El modelo queda guardado en la colección para detectar mezclas.
        collection_metadata={"embedding_model": settings.embedding_model},
        collection_configuration={"hnsw": {"space": "cosine"}},
        create_collection_if_not_exists=crear,
    )


def verificar_modelo(vectorstore: Any, settings: Settings) -> None:
    guardado = (vectorstore._collection.metadata or {}).get("embedding_model")
    if guardado != settings.embedding_model:
        raise ConfigError(
            f"La colección '{settings.collection_name}' se indexó con '{guardado}', pero EMBEDDING_MODEL="
            f"'{settings.embedding_model}'. Reindexá con: python scripts/ingest.py --reindex"
        )


_LOCK = threading.Lock()


def abrir_vectorstore() -> Any:
    """Abre la colección existente para consultar (falla claro si no se indexó).

    El lock importa: el agente pide varias búsquedas EN PARALELO (ToolNode las
    corre en hilos) y abrir el cliente de Chroma a la vez desde dos hilos falla.
    """
    with _LOCK:
        return _abrir()


@lru_cache(maxsize=1)
def _abrir() -> Any:
    settings = get_settings()
    try:
        vs = crear_vectorstore(settings, crear=False)
    except Exception as exc:  # chromadb lanza NotFoundError/ValueError según versión
        raise ConfigError("No existe el índice de contratos. Corré antes: python scripts/ingest.py") from exc
    verificar_modelo(vs, settings)
    return vs
