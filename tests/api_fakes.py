"""Piezas para testear la API SIN API keys y SIN Redis real.

- fakeredis.FakeAsyncRedis reemplaza a redis.asyncio (cola, hashes, WATCH/MULTI).
- MemorySaver (crear_checkpointer del M6) reemplaza a AsyncRedisSaver: el grafo
  se pausa y se reanuda igual, porque la lógica es la del checkpointer, no la de Redis.
- Los LLMs son los simulados del M6 (tests/fakes.py).
"""
import asyncio
import dataclasses
from typing import Any

import fakeredis
from langchain_core.runnables import RunnableLambda

from agents.analyst_agent import SalidaAnalista
from app.graph import build_api_graph
from app.job_store import JobStore
from app.worker import Servicios
from config import ApiSettings, Settings
from graph import crear_checkpointer
from llm import LLMs
from state import AnalysisResult
from tests.fakes import PROYECCION, FakeLLM, estructurado_base, resultados_cn001, supervisor_guionado
from tests.test_graph import llms_simulados

CONSULTA_SIMPLE = "¿Cuánto costará StreamVista en 12 meses?"
CONSULTA_ACCION = "Calculá cuánto costará StreamVista en 12 meses y registrá una solicitud de renegociación."


def api_settings(**cambios: Any) -> ApiSettings:
    base = {
        "worker_concurrency": 2,
        "job_timeout_seconds": 30,
        "shutdown_grace_seconds": 0.5,
        "hitl_cost_threshold_usd": 1000.0,       # por defecto, la regla 2 no salta
        "hitl_amount_threshold_ars": 1_000_000,
        "tipo_cambio_ars_por_usd": 1000,
        "observability_backend": "none",
    }
    return dataclasses.replace(ApiSettings(), **{**base, **cambios})


def settings_m6(**cambios: Any) -> Settings:
    return dataclasses.replace(Settings(), **{"max_steps": 12, "max_revisions": 2, "recursion_limit": 25, **cambios})


def llms_flujo_feliz() -> LLMs:
    return llms_simulados(supervisor_guionado(["investigador", "analista", "sintetizador"]))


def llms_con_costo_adicional() -> LLMs:
    """Como el flujo feliz, pero el analista también informa costo_adicional_12m
    (lo que la acción de renegociación busca ahorrar)."""
    llms = llms_flujo_feliz()
    base = estructurado_base()

    def estructurado(schema: Any, entrada: Any) -> Any:
        if schema is SalidaAnalista:
            extra = AnalysisResult(
                metrica="costo_adicional_12m", valor=PROYECCION["diferencia"], unidad="USD",
                formula="costo proyectado - costo sin ajuste", inputs=["CN-2026-001 §4", "CN-2026-001 §5"],
                supuestos=["suscriptores = mínimo garantizado"], contrato_id="CN-2026-001", aplica_ajuste=True)
            return SalidaAnalista(resultados=resultados_cn001() + [extra], datos_faltantes=[], resumen="Proyección.")
        return base(schema, entrada)

    llms.analista.estructurado = estructurado
    return llms


class SupervisorQueFalla(FakeLLM):
    """Simula una caída de la API del LLM dentro de un nodo."""

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        def falla(_: Any) -> Any:
            raise RuntimeError("API del LLM caída (simulada)")
        return RunnableLambda(falla)


class SupervisorLento(FakeLLM):
    """Simula un LLM colgado (async, para que el timeout pueda cancelarlo)."""

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        async def lento(_: Any) -> Any:
            await asyncio.sleep(60)
        return RunnableLambda(lambda _: None, afunc=lento)


def crear_servicios_falsos(llms: LLMs | None = None, *, api: ApiSettings | None = None,
                           settings: Settings | None = None, redis: Any = None, checkpointer: Any = None,
                           grafo: Any = None) -> Servicios:
    api = api or api_settings()
    settings = settings or settings_m6()
    redis = redis or fakeredis.FakeAsyncRedis(decode_responses=True)
    checkpointer = checkpointer or crear_checkpointer()
    grafo = grafo or build_api_graph(checkpointer, llms or llms_flujo_feliz(), settings, api, redis)
    store = JobStore(redis, ttl_seconds=api.job_ttl_seconds, queue_key=api.queue_key)
    return Servicios(store, grafo, api, settings, redis, checkpointer)
