"""Herramientas de cálculo contra casos conocidos (sin LLM ni API keys)."""
import unittest

from tools.analysis_tools import (
    AjusteInput, ajustar_precios, calcular_ajuste, comparar_contratos, proyectar, proyectar_costo,
    validar_datos_contrato,
)


class TestCalcularAjuste(unittest.TestCase):
    def test_trimestral_sin_tope(self):
        r = ajustar_precios(100, inflacion_mensual=1.0, frecuencia_meses=3, tope_pct=None, meses=12)
        # Ajustes al inicio de los meses 4, 7 y 10, cada uno de (1.01^3 - 1) = 3.0301 %.
        self.assertEqual([a["mes"] for a in r["ajustes"]], [4, 7, 10])
        self.assertEqual(r["precios_mensuales"][:3], [100, 100, 100])
        self.assertAlmostEqual(r["ajustes"][0]["ajuste_aplicado_pct"], 3.0301, places=4)
        self.assertAlmostEqual(r["precio_final"], 100 * 1.01 ** 9, places=3)
        self.assertFalse(any(a["tope_aplicado"] for a in r["ajustes"]))

    def test_trimestral_con_tope(self):
        r = ajustar_precios(100, inflacion_mensual=1.0, frecuencia_meses=3, tope_pct=2.0)
        self.assertTrue(all(a["tope_aplicado"] for a in r["ajustes"]))
        self.assertAlmostEqual(r["precio_final"], 100 * 1.02 ** 3, places=3)

    def test_tope_que_no_se_alcanza(self):
        r = ajustar_precios(1.2, inflacion_mensual=0.3, frecuencia_meses=6, tope_pct=3.0)
        self.assertEqual(len(r["ajustes"]), 1)  # semestral: solo en el mes 7
        self.assertFalse(r["ajustes"][0]["tope_aplicado"])
        self.assertAlmostEqual(r["precio_final"], 1.2 * 1.003 ** 6, places=4)

    def test_mensual_con_tope_caso_pantallasur(self):
        # CN-2026-003: ARS 780, IPC 2.3 % mensual, ajuste mensual con tope 2 %.
        r = ajustar_precios(780, inflacion_mensual=2.3, frecuencia_meses=1, tope_pct=2.0)
        self.assertEqual(len(r["ajustes"]), 11)
        self.assertAlmostEqual(r["precio_final"], 780 * 1.02 ** 11, places=2)

    def test_frecuencia_anual_no_ajusta_dentro_de_12_meses(self):
        r = ajustar_precios(1.5, inflacion_mensual=0.3, frecuencia_meses=12, tope_pct=4.0)
        self.assertEqual(r["ajustes"], [])
        self.assertEqual(r["incremento_precio_pct"], 0.0)

    def test_tool_devuelve_sobre_estandar(self):
        r = calcular_ajuste.invoke({"precio": 100, "inflacion_mensual": 1, "frecuencia_meses": 6})
        self.assertEqual(set(r), {"ok", "data", "error", "sugerencia"})
        self.assertTrue(r["ok"])


class TestProyectarYComparar(unittest.TestCase):
    def test_proyeccion_sin_ajuste(self):
        r = proyectar(1.2, 50_000, 12)
        self.assertEqual(r["costo_proyectado"], 720_000.0)
        self.assertEqual(r["incremento_pct"], 0.0)

    def test_proyeccion_con_ajuste_semestral(self):
        r = proyectar(1.2, 50_000, 12, AjusteInput(inflacion_mensual=0.3, frecuencia_meses=6, tope_pct=3.0))
        esperado = 1.2 * 50_000 * 6 + 1.2 * 1.003 ** 6 * 50_000 * 6
        self.assertAlmostEqual(r["costo_proyectado"], esperado, delta=0.5)
        self.assertAlmostEqual(r["diferencia"], esperado - 720_000, delta=0.5)
        self.assertEqual([a["mes"] for a in r["ajustes"]], [7])  # semestral: un solo ajuste, en el mes 7

    def test_tool_proyectar_acepta_ajuste_como_dict(self):
        r = proyectar_costo.invoke({"precio": 10, "suscriptores": 1, "meses": 2,
                                    "ajuste": {"inflacion_mensual": 10, "frecuencia_meses": 1}})
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["data"]["costo_proyectado"], 21.0)

    def test_ranking_por_incremento_y_desempate_sin_tope(self):
        base = {"moneda": "ARS", "costo_sin_ajuste": 100.0}
        r = comparar_contratos.invoke({"resultados": [
            {**base, "contrato_id": "CN-2026-001", "proveedor": "A", "costo_proyectado": 105.0, "tiene_tope": True},
            {**base, "contrato_id": "CN-2026-002", "proveedor": "B", "costo_proyectado": 110.0, "tiene_tope": True},
            {**base, "contrato_id": "CN-2026-003", "proveedor": "C", "costo_proyectado": 105.0, "tiene_tope": False},
        ]})
        orden = [f["contrato_id"] for f in r["data"]["ranking"]]
        self.assertEqual(orden, ["CN-2026-002", "CN-2026-003", "CN-2026-001"])
        self.assertEqual(r["data"]["ranking"][0]["posicion"], 1)


class TestValidarDatosContrato(unittest.TestCase):
    COMPLETO = {"contrato_id": "CN-2026-001", "proveedor": "StreamVista", "precio_por_suscriptor": 1.2, "moneda": "USD",
                "minimo_suscriptores": 50_000, "tiene_ajuste": True, "indice": "CPI", "frecuencia_meses": 6, "tope_pct": 3.0}

    def validar(self, **cambios):
        datos = {k: v for k, v in {**self.COMPLETO, **cambios}.items() if v is not None}
        r = validar_datos_contrato.invoke(datos)
        self.assertTrue(r["ok"])
        return r["data"]

    def test_datos_completos(self):
        self.assertTrue(self.validar()["completo"])

    def test_ajuste_sin_indice_ni_frecuencia(self):
        r = self.validar(indice=None, frecuencia_meses=None)
        self.assertFalse(r["completo"])
        self.assertEqual(r["faltantes"], ["indice", "frecuencia_meses"])

    def test_falta_el_precio(self):
        r = self.validar(precio_por_suscriptor=None)
        self.assertIn("precio_por_suscriptor", r["faltantes"])

    def test_tope_sin_ajuste_es_incoherente(self):
        r = self.validar(tiene_ajuste=False, indice=None, frecuencia_meses=None, tope_pct=3.0)
        self.assertFalse(r["completo"])
        self.assertEqual(r["faltantes"], [])
        self.assertTrue(any("tiene_ajuste es false" in i for i in r["incoherencias"]))

    def test_indice_que_no_corresponde_a_la_moneda(self):
        r = self.validar(indice="IPC")
        self.assertFalse(r["completo"])


if __name__ == "__main__":
    unittest.main()
