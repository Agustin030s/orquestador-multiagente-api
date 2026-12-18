"""Worker con LLMs simulados: DONE, FAILED (excepción y timeout), HITL y recuperación.

Se usa fakeredis + MemorySaver. MemorySaver hace de "almacenamiento externo"
del checkpointer: si un grafo NUEVO (otro proceso) usa el mismo checkpointer,
retoma el job pausado. En producción ese papel lo cumple Redis (AsyncRedisSaver).
"""
import asyncio
import json
import os
import unittest
from unittest import mock

from app.graph import build_api_graph
from app.hitl import aplicar_decision
from app.schemas import ApprovalRequest, JobStatus
from app.worker import procesar_job, recuperar_jobs
from llm import LLMs
from tests.api_fakes import (
    CONSULTA_ACCION, CONSULTA_SIMPLE, SupervisorLento, SupervisorQueFalla, api_settings, crear_servicios_falsos,
    llms_con_costo_adicional, llms_flujo_feliz,
)
from tests.fakes import RESPUESTA_OK


@mock.patch.dict(os.environ, {"TAVILY_API_KEY": ""})  # inflación desde la fuente simulada
class TestWorker(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 5

    async def correr(self, serv, consulta=CONSULTA_SIMPLE):
        job, _ = await serv.store.crear(consulta)
        job_id = await serv.store.desencolar(1)
        await procesar_job(job_id, serv, "test")
        return await serv.store.obtener(job.job_id)

    async def reanudar(self, serv, job_id, aprobado: bool):
        await aplicar_decision(serv.store, job_id, ApprovalRequest(approved=aprobado, approver="tester", comment="c"))
        self.assertEqual(await serv.store.desencolar(1), job_id)  # /approve reencola
        await procesar_job(job_id, serv, "test")
        return await serv.store.obtener(job_id)

    # ------------------------------------------------------------------ DONE
    async def test_flujo_completo_termina_done(self):
        serv = crear_servicios_falsos(llms_flujo_feliz())
        job = await self.correr(serv)
        self.assertEqual(job.status, JobStatus.DONE, job.error)
        self.assertEqual(job.result["respuesta"], RESPUESTA_OK)
        self.assertTrue(job.result["validada"])
        self.assertEqual(job.attempts, 1)
        self.assertIsNotNone(job.finished_at)
        self.assertIsNotNone(job.usage.costo_previo_estimado_usd)
        self.assertIn("investigador", job.result["agentes"])

    # ------------------------------------------------------------------ FAILED
    async def test_excepcion_en_un_nodo_deja_failed_con_el_error(self):
        llms = llms_flujo_feliz()
        llms.supervisor = SupervisorQueFalla()
        job = await self.correr(crear_servicios_falsos(llms))
        self.assertEqual(job.status, JobStatus.FAILED)
        self.assertEqual(job.error.tipo, "RuntimeError")
        self.assertIn("API del LLM caída", job.error.mensaje)
        self.assertIsNotNone(job.finished_at)

    async def test_timeout_deja_failed(self):
        llms = llms_flujo_feliz()
        llms.supervisor = SupervisorLento()
        serv = crear_servicios_falsos(llms, api=api_settings(job_timeout_seconds=1))
        job = await self.correr(serv)
        self.assertEqual(job.status, JobStatus.FAILED)
        self.assertEqual(job.error.tipo, "TimeoutError")
        self.assertIn("JOB_TIMEOUT_SECONDS", job.error.mensaje)

    # ------------------------------------------------------------------ HITL
    async def test_accion_critica_aprobada_se_ejecuta_y_termina_done(self):
        serv = crear_servicios_falsos(llms_con_costo_adicional())
        job = await self.correr(serv, CONSULTA_ACCION)
        self.assertEqual(job.status, JobStatus.AWAITING_APPROVAL, job.error)
        self.assertEqual(job.pending_approval["fase"], "final")
        self.assertIn("regla 1", job.pending_approval["motivo"])
        self.assertEqual(job.pending_approval["accion_propuesta"]["contrato_id"], "CN-2026-001")
        self.assertEqual(await serv.redis.llen(serv.api.outbox_key), 0)  # nada se ejecutó todavía

        job = await self.reanudar(serv, job.job_id, aprobado=True)
        self.assertEqual(job.status, JobStatus.DONE, job.error)
        self.assertEqual(job.attempts, 2)
        self.assertTrue(job.approval.approved)
        self.assertIsNone(job.pending_approval)
        self.assertEqual(job.result["accion_ejecutada"]["contrato_id"], "CN-2026-001")
        solicitud = json.loads(await serv.redis.lindex(serv.api.outbox_key, 0))
        self.assertEqual(solicitud["proveedor"], "StreamVista")

    async def test_accion_rechazada_termina_rejected_sin_ejecutar(self):
        serv = crear_servicios_falsos(llms_con_costo_adicional())
        job = await self.correr(serv, CONSULTA_ACCION)
        job = await self.reanudar(serv, job.job_id, aprobado=False)
        self.assertEqual(job.status, JobStatus.REJECTED)
        self.assertEqual(job.result["respuesta"], RESPUESTA_OK)  # la respuesta del análisis se entrega igual
        self.assertIsNone(job.result["accion_ejecutada"])
        self.assertEqual(await serv.redis.llen(serv.api.outbox_key), 0)

    async def test_presupuesto_critico_pausa_antes_de_los_especialistas(self):
        serv = crear_servicios_falsos(llms_flujo_feliz(), api=api_settings(hitl_cost_threshold_usd=0.0))
        job = await self.correr(serv)
        self.assertEqual(job.status, JobStatus.AWAITING_APPROVAL)
        self.assertEqual(job.pending_approval["fase"], "presupuesto")
        valores = (await serv.grafo.aget_state({"configurable": {"thread_id": job.job_id}})).values
        self.assertEqual(valores["research_findings"], [])  # ningún agente gastó tokens todavía
        job = await self.reanudar(serv, job.job_id, aprobado=True)
        self.assertEqual(job.status, JobStatus.DONE, job.error)

    async def test_job_pausado_se_retoma_desde_otro_proceso(self):
        """El estado vive en el checkpointer, no en la memoria del worker: un grafo
        recién compilado (como tras reiniciar la API) retoma el job pausado."""
        primero = crear_servicios_falsos(llms_con_costo_adicional())
        job = await self.correr(primero, CONSULTA_ACCION)
        self.assertEqual(job.status, JobStatus.AWAITING_APPROVAL)

        llms = llms_con_costo_adicional()
        grafo_nuevo = build_api_graph(primero.checkpointer, llms, primero.settings, primero.api, primero.redis)
        reiniciado = crear_servicios_falsos(redis=primero.redis, checkpointer=primero.checkpointer, grafo=grafo_nuevo)
        job = await self.reanudar(reiniciado, job.job_id, aprobado=True)
        self.assertEqual(job.status, JobStatus.DONE, job.error)
        self.assertEqual(llms.investigador.llamadas, 0)  # no se repitió ningún agente: solo la acción
        self.assertEqual(await reiniciado.redis.llen(reiniciado.api.outbox_key), 1)

    # ------------------------------------------------------------------ recuperación
    async def test_recuperacion_reencola_jobs_running_huerfanos(self):
        serv = crear_servicios_falsos(llms_flujo_feliz())
        huerfano, _ = await serv.store.crear("consulta huérfana")
        ocupado, _ = await serv.store.crear("consulta en curso")
        await serv.store.desencolar(1)
        await serv.store.desencolar(1)
        for j in (huerfano, ocupado):
            await serv.store.transicionar(j.job_id, JobStatus.RUNNING)
        await serv.store.tomar_lock(ocupado.job_id, "otro-proceso", 60)  # este lo procesa otro worker vivo
        self.assertEqual(await recuperar_jobs(serv.store), [huerfano.job_id])
        await procesar_job(await serv.store.desencolar(1), serv, "test")
        self.assertEqual((await serv.store.obtener(huerfano.job_id)).status, JobStatus.DONE)

    async def test_job_terminado_no_se_reprocesa(self):
        serv = crear_servicios_falsos(llms_flujo_feliz())
        job = await self.correr(serv)
        await procesar_job(job.job_id, serv, "test")  # llega otra vez a la cola por error
        self.assertEqual((await serv.store.obtener(job.job_id)).attempts, 1)


if __name__ == "__main__":
    unittest.main()
