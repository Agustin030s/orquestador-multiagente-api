"""API con httpx.AsyncClient + ASGITransport (sin red, sin Redis real, sin API keys).

ASGITransport no ejecuta el lifespan por sí solo: se abre con
app.router.lifespan_context(app), así arrancan los workers in-process igual
que en producción (pero con fakeredis, MemorySaver y LLMs simulados).
"""
import asyncio
import os
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import httpx

from app.main import crear_app
from tests.api_fakes import CONSULTA_ACCION, CONSULTA_SIMPLE, crear_servicios_falsos, llms_con_costo_adicional

CLAVE = "clave-de-test"


class GrafoLento:
    """Grafo simulado que tarda mucho: sirve para probar que POST /tasks no lo espera."""

    async def aget_state(self, config):
        return SimpleNamespace(values={}, interrupts=(), next=())

    async def astream(self, *args, **kwargs):
        await asyncio.sleep(30)
        yield {}


@mock.patch.dict(os.environ, {"TAVILY_API_KEY": "", "APPROVAL_API_KEY": CLAVE})
class TestApi(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 5

    async def abrir(self, servicios):
        async def fabrica():
            return servicios

        app = crear_app(fabrica, precalentar=False)
        contexto = app.router.lifespan_context(app)
        await contexto.__aenter__()
        self.addAsyncCleanup(contexto.__aexit__, None, None, None)
        cliente = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(cliente.aclose)
        return cliente

    async def esperar(self, cliente, job_id, estados, limite=15.0):
        inicio = time.monotonic()
        while time.monotonic() - inicio < limite:
            cuerpo = (await cliente.get(f"/tasks/{job_id}")).json()
            if cuerpo["status"] in estados:
                return cuerpo
            await asyncio.sleep(0.05)
        self.fail(f"El job {job_id} no llegó a {estados}: quedó en {cuerpo['status']}")

    # ------------------------------------------------------------------ POST /tasks
    async def test_post_responde_202_sin_esperar_al_grafo(self):
        cliente = await self.abrir(crear_servicios_falsos(grafo=GrafoLento()))
        inicio = time.perf_counter()
        r = await cliente.post("/tasks", json={"query": CONSULTA_SIMPLE})
        self.assertLess(time.perf_counter() - inicio, 1.0)  # el grafo tarda 30 s; la respuesta, no
        self.assertEqual(r.status_code, 202)
        cuerpo = r.json()
        self.assertEqual(cuerpo["status_url"], f"/tasks/{cuerpo['job_id']}")
        estado = await self.esperar(cliente, cuerpo["job_id"], {"RUNNING"})
        self.assertEqual(estado["attempts"], 1)
        # Mientras el worker "trabaja", la API sigue respondiendo.
        self.assertEqual((await cliente.get("/health")).status_code, 200)

    async def test_idempotency_key_devuelve_el_mismo_job(self):
        cliente = await self.abrir(crear_servicios_falsos(grafo=GrafoLento()))
        cabeceras = {"Idempotency-Key": "pedido-123"}
        a = (await cliente.post("/tasks", json={"query": CONSULTA_SIMPLE}, headers=cabeceras)).json()
        b = (await cliente.post("/tasks", json={"query": CONSULTA_SIMPLE}, headers=cabeceras)).json()
        self.assertEqual(a["job_id"], b["job_id"])
        self.assertTrue(b["idempotent_replay"])

    async def test_consulta_invalida_da_422_con_formato_uniforme(self):
        cliente = await self.abrir(crear_servicios_falsos(grafo=GrafoLento()))
        r = await cliente.post("/tasks", json={"query": "corta"})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"], "validation_error")

    # ------------------------------------------------------------------ GET
    async def test_job_inexistente_da_404(self):
        cliente = await self.abrir(crear_servicios_falsos(grafo=GrafoLento()))
        r = await cliente.get("/tasks/no-existe")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["error"], "not_found")

    async def test_health_informa_redis_checkpointer_y_workers(self):
        cliente = await self.abrir(crear_servicios_falsos(grafo=GrafoLento()))
        cuerpo = (await cliente.get("/health")).json()
        self.assertEqual(cuerpo["status"], "ok")
        self.assertTrue(cuerpo["redis"]["ok"])
        self.assertTrue(cuerpo["checkpointer"]["ok"])
        self.assertEqual(cuerpo["workers_activos"], 2)

    # ------------------------------------------------------------------ /approve
    async def test_approve_sin_clave_da_401(self):
        cliente = await self.abrir(crear_servicios_falsos(grafo=GrafoLento()))
        job_id = (await cliente.post("/tasks", json={"query": CONSULTA_SIMPLE})).json()["job_id"]
        cuerpo = {"approved": True, "approver": "x"}
        self.assertEqual((await cliente.post(f"/tasks/{job_id}/approve", json=cuerpo)).status_code, 401)
        r = await cliente.post(f"/tasks/{job_id}/approve", json=cuerpo, headers={"X-Approval-Key": "mala"})
        self.assertEqual(r.status_code, 401)

    async def test_aprobar_un_job_que_no_espera_da_409(self):
        cliente = await self.abrir(crear_servicios_falsos(grafo=GrafoLento()))
        job_id = (await cliente.post("/tasks", json={"query": CONSULTA_SIMPLE})).json()["job_id"]
        r = await cliente.post(f"/tasks/{job_id}/approve", json={"approved": True, "approver": "x"},
                               headers={"X-Approval-Key": CLAVE})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["error"], "conflict")

    async def test_aprobar_job_inexistente_da_404(self):
        cliente = await self.abrir(crear_servicios_falsos(grafo=GrafoLento()))
        r = await cliente.post("/tasks/no-existe/approve", json={"approved": True, "approver": "x"},
                               headers={"X-Approval-Key": CLAVE})
        self.assertEqual(r.status_code, 404)

    # ------------------------------------------------------------------ flujo completo por HTTP
    async def test_flujo_hitl_completo_por_http(self):
        cliente = await self.abrir(crear_servicios_falsos(llms_con_costo_adicional()))
        job_id = (await cliente.post("/tasks", json={"query": CONSULTA_ACCION})).json()["job_id"]
        esperando = await self.esperar(cliente, job_id, {"AWAITING_APPROVAL", "FAILED", "DONE"})
        self.assertEqual(esperando["status"], "AWAITING_APPROVAL", esperando.get("error"))
        self.assertIn("regla 1", esperando["pending_approval"]["motivo"])

        bandeja = (await cliente.get("/tasks", params={"status": "AWAITING_APPROVAL"})).json()
        self.assertEqual([j["job_id"] for j in bandeja["items"]], [job_id])

        r = await cliente.post(f"/tasks/{job_id}/approve", headers={"X-Approval-Key": CLAVE},
                               json={"approved": True, "comment": "ok", "approver": "compras"})
        self.assertEqual(r.status_code, 200)
        final = await self.esperar(cliente, job_id, {"DONE", "FAILED", "REJECTED"})
        self.assertEqual(final["status"], "DONE", final.get("error"))
        self.assertEqual(final["result"]["accion_ejecutada"]["contrato_id"], "CN-2026-001")
        self.assertEqual(final["approval"]["approver"], "compras")


if __name__ == "__main__":
    unittest.main()
