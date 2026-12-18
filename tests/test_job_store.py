"""Job store en Redis (con fakeredis): creación, idempotencia, transiciones, cola y locks."""
import asyncio
import unittest

import fakeredis

from app.hitl import aplicar_decision
from app.job_store import JobNoEncontrado, JobStore, TransicionInvalida
from app.schemas import ApprovalRequest, JobStatus


class TestJobStore(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        self.store = JobStore(self.redis, ttl_seconds=600)

    async def test_crear_guarda_pending_con_ttl_y_encola(self):
        job, creado = await self.store.crear("consulta de prueba")
        self.assertTrue(creado)
        self.assertEqual(job.status, JobStatus.PENDING)
        self.assertGreater(await self.redis.ttl(f"job:{job.job_id}"), 0)
        self.assertEqual(await self.redis.hget(f"job:{job.job_id}", "status"), '"PENDING"')
        self.assertEqual(await self.store.desencolar(1), job.job_id)
        self.assertEqual(await self.store.ids_en_estado(JobStatus.PENDING), [job.job_id])

    async def test_idempotency_key_no_duplica(self):
        a, creado_a = await self.store.crear("consulta de prueba", "clave-1")
        b, creado_b = await self.store.crear("consulta de prueba", "clave-1")
        self.assertTrue(creado_a)
        self.assertFalse(creado_b)
        self.assertEqual(a.job_id, b.job_id)
        self.assertEqual(await self.store.largo_cola(), 1)

    async def test_transiciones_validas_e_invalidas(self):
        job, _ = await self.store.crear("consulta de prueba")
        job = await self.store.transicionar(job.job_id, JobStatus.RUNNING, attempts=1)
        self.assertIsNotNone(job.started_at)
        job = await self.store.transicionar(job.job_id, JobStatus.DONE, result={"respuesta": "ok"})
        self.assertIsNotNone(job.finished_at)
        with self.assertRaises(TransicionInvalida):
            await self.store.transicionar(job.job_id, JobStatus.RUNNING)  # DONE es terminal
        self.assertEqual(await self.store.ids_en_estado(JobStatus.DONE), [job.job_id])
        self.assertEqual(await self.store.ids_en_estado(JobStatus.RUNNING), [])
        with self.assertRaises(JobNoEncontrado):
            await self.store.transicionar("no-existe", JobStatus.RUNNING)

    async def test_desde_exige_el_estado_de_origen(self):
        job, _ = await self.store.crear("consulta de prueba")
        await self.store.transicionar(job.job_id, JobStatus.RUNNING)
        with self.assertRaises(TransicionInvalida):  # RUNNING -> RUNNING vale, pero no "desde AWAITING"
            await self.store.transicionar(job.job_id, JobStatus.RUNNING, desde={JobStatus.AWAITING_APPROVAL})

    async def test_dos_aprobaciones_simultaneas_solo_gana_una(self):
        job, _ = await self.store.crear("consulta de prueba")
        await self.store.transicionar(job.job_id, JobStatus.RUNNING)
        await self.store.transicionar(job.job_id, JobStatus.AWAITING_APPROVAL, pending_approval={"fase": "final"})
        pedido = ApprovalRequest(approved=True, approver="a")
        resultados = await asyncio.gather(aplicar_decision(self.store, job.job_id, pedido),
                                          aplicar_decision(self.store, job.job_id, pedido), return_exceptions=True)
        self.assertEqual(sum(isinstance(r, TransicionInvalida) for r in resultados), 1)
        self.assertEqual((await self.store.obtener(job.job_id)).status, JobStatus.RUNNING)

    async def test_listar_filtra_por_estado_y_limpia_vencidos(self):
        a, _ = await self.store.crear("consulta uno larga")
        b, _ = await self.store.crear("consulta dos larga")
        await self.store.transicionar(b.job_id, JobStatus.RUNNING)
        self.assertEqual([j.job_id for j in await self.store.listar(JobStatus.PENDING)], [a.job_id])
        await self.redis.delete(f"job:{a.job_id}")  # simula que venció el TTL
        self.assertEqual(await self.store.listar(JobStatus.PENDING), [])
        self.assertEqual(await self.store.ids_en_estado(JobStatus.PENDING), [])

    async def test_lock_solo_lo_toma_un_worker(self):
        self.assertTrue(await self.store.tomar_lock("x", "w1", 10))
        self.assertFalse(await self.store.tomar_lock("x", "w2", 10))
        await self.store.liberar_lock("x", "w2")  # no es el dueño: no lo libera
        self.assertFalse(await self.store.tomar_lock("x", "w2", 10))
        await self.store.liberar_lock("x", "w1")
        self.assertTrue(await self.store.tomar_lock("x", "w2", 10))


if __name__ == "__main__":
    unittest.main()
