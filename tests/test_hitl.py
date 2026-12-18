"""Reglas de criticidad del HITL, propuesta de acción, outbox y serialización de checkpoints."""
import json
import unittest

import fakeredis

from app.graph import TIPOS_ESTADO, estado_inicial_api, serializador_redis
from app.hitl import (
    crear_herramienta_renegociacion, estimar_costo_previo, is_critical, monto_involucrado, proponer_accion,
)
from state import AnalysisResult
from tests.api_fakes import CONSULTA_ACCION, api_settings, settings_m6
from tests.fakes import PROYECCION, findings_cn001, resultados_cn001

ADICIONAL = AnalysisResult(metrica="costo_adicional_12m", valor=PROYECCION["diferencia"], unidad="USD", formula="f",
                           inputs=["CN-2026-001 §4"], supuestos=[], contrato_id="CN-2026-001", aplica_ajuste=True)


def estado(**cambios):
    base = estado_inicial_api("¿Qué cláusulas tiene StreamVista?")
    base.update(cambios)
    return base


class TestEstimacionDeCosto(unittest.TestCase):
    def test_consulta_amplia_con_calculos_supera_el_umbral(self):
        e = estimar_costo_previo("¿Cuánto costaría cada contrato con ajuste en 12 meses? ¿Cuál renegociar primero?",
                                 settings_m6())
        self.assertEqual(e["perfil"], "calculo")
        self.assertGreater(e["costo_usd"], 0.05)

    def test_un_proveedor_reduce_el_alcance(self):
        e = estimar_costo_previo("¿Cuánto costará StreamVista en 12 meses?", settings_m6())
        self.assertEqual(e["contratos_nombrados"], ["CN-2026-001"])
        self.assertLess(e["costo_usd"], 0.05)

    def test_consulta_sin_calculos_es_barata(self):
        e = estimar_costo_previo("¿Qué contratos tienen penalidad por rescisión anticipada?", settings_m6())
        self.assertEqual(e["perfil"], "consulta")
        self.assertLess(e["costo_usd"], 0.05)


class TestIsCritical(unittest.TestCase):
    def setUp(self):
        self.api = api_settings(hitl_cost_threshold_usd=0.05, hitl_amount_threshold_ars=1_000_000)

    def test_regla_2_costo_estimado_antes_de_ejecutar(self):
        critica, motivo = is_critical(estado(costo_estimado_usd=0.10), self.api)
        self.assertTrue(critica)
        self.assertIn("regla 2", motivo)
        self.assertFalse(is_critical(estado(costo_estimado_usd=0.01), self.api)[0])

    def test_regla_2_no_se_repite_si_ya_se_aprobo(self):
        aprobado = estado(costo_estimado_usd=0.10, aprobaciones=[{"fase": "presupuesto", "approved": True}])
        self.assertFalse(is_critical(aprobado, self.api)[0])

    def test_regla_1_accion_con_efectos_secundarios(self):
        accion = {"tipo": "registrar_solicitud_renegociacion", "contrato_id": "CN-2026-001",
                  "ahorro_estimado": 10.0, "moneda": "ARS"}
        critica, motivo = is_critical(estado(task_completed=True, accion_propuesta=accion), self.api)
        self.assertTrue(critica)
        self.assertIn("regla 1", motivo)
        self.assertNotIn("regla 3", motivo)  # ARS 10 no supera el umbral

    def test_regla_3_monto_involucrado_en_usd_convertido(self):
        s = estado(task_completed=True, analysis_results=resultados_cn001() + [ADICIONAL])
        monto, _ = monto_involucrado(s, self.api)
        self.assertAlmostEqual(monto, PROYECCION["diferencia"] * 1000)
        critica, motivo = is_critical(s, self.api)
        self.assertTrue(critica)
        self.assertIn("regla 3", motivo)
        self.assertFalse(is_critical(s, api_settings(hitl_amount_threshold_ars=1e12))[0])

    def test_tarea_sin_riesgo_no_es_critica(self):
        s = estado(task_completed=True, analysis_results=resultados_cn001(), costo_estimado_usd=0.01)
        self.assertEqual(is_critical(s, self.api), (False, ""))


class TestProponerAccion(unittest.TestCase):
    def test_sin_verbo_de_accion_no_se_propone_nada(self):
        s = estado(task="¿Cuál conviene renegociar primero?", analysis_results=resultados_cn001() + [ADICIONAL])
        self.assertIsNone(proponer_accion(s)[0])

    def test_propone_el_contrato_calculado_con_su_ahorro(self):
        s = estado(task=CONSULTA_ACCION, research_findings=findings_cn001(),
                   analysis_results=resultados_cn001() + [ADICIONAL])
        accion, _ = proponer_accion(s)
        self.assertEqual(accion["contrato_id"], "CN-2026-001")
        self.assertEqual(accion["ahorro_estimado"], PROYECCION["diferencia"])
        self.assertEqual(accion["moneda"], "USD")

    def test_usa_el_primero_del_ranking(self):
        ranking = [AnalysisResult(metrica="posicion_renegociacion", valor=p, unidad="posición", formula="f", inputs=[],
                                  supuestos=[], contrato_id=c, aplica_ajuste=True)
                   for c, p in (("CN-2026-003", 2), ("CN-2026-008", 1))]
        accion, _ = proponer_accion(estado(task="Registrá una solicitud de renegociación del primero",
                                           analysis_results=ranking))
        self.assertEqual(accion["contrato_id"], "CN-2026-008")


class TestOutbox(unittest.IsolatedAsyncioTestCase):
    async def test_registra_una_sola_vez_con_clave_de_idempotencia(self):
        redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        herramienta = crear_herramienta_renegociacion(redis, "outbox:renegociaciones")
        args = {"contrato_id": "CN-2026-001", "motivo": "test", "ahorro_estimado": 10.0, "moneda": "USD",
                "clave_idempotencia": "job-1:CN-2026-001"}
        primera = await herramienta.ainvoke(args)
        segunda = await herramienta.ainvoke(args)
        self.assertTrue(primera["ok"])
        self.assertTrue(segunda["data"]["duplicada"])
        self.assertEqual(await redis.llen("outbox:renegociaciones"), 1)
        self.assertEqual(json.loads(await redis.lindex("outbox:renegociaciones", 0))["proveedor"], "StreamVista")

    async def test_contrato_inexistente_falla_sin_escribir(self):
        redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        herramienta = crear_herramienta_renegociacion(redis, "outbox:renegociaciones")
        resultado = await herramienta.ainvoke({"contrato_id": "CN-2026-999", "motivo": "x"})
        self.assertFalse(resultado["ok"])
        self.assertEqual(await redis.llen("outbox:renegociaciones"), 0)


class TestSerializacionCheckpointRedis(unittest.TestCase):
    """Sin la allowlist, AsyncRedisSaver devolvería los artefactos como dict y el
    código del M6 (f.datos, c.agent...) fallaría al reanudar un job desde Redis."""

    def test_los_artefactos_vuelven_como_modelos(self):
        serde = serializador_redis()
        valores = {"research_findings": findings_cn001(), "analysis_results": resultados_cn001()}
        recuperado = serde.loads_typed(serde.dumps_typed(valores))
        self.assertEqual(recuperado, valores)
        self.assertEqual(type(recuperado["research_findings"][0].datos).__name__, "DatosClausula")
        self.assertIn("ResearchFinding", TIPOS_ESTADO)


if __name__ == "__main__":
    unittest.main()
