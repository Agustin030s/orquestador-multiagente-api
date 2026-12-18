"""Elección del dato de inflación entre resultados web (sin red: resultados de ejemplo reales)."""
import unittest

from tools.search_tools import elegir_dato_inflacion

# Fragmentos reales que antes producían datos equivocados.
VEREDICTA = {"url": "https://veredicta.com.ar/valores/inflacion-mensual/2026", "title": "Inflación mensual 2026",
             "content": "Inflación mensual (IPC INDEC) en 2026INDEC\n\nDesde el 01/01/2026\n\n2,90 % mensual\n\n"
                        "Último dato (01/10/2026)\n\n2,20 % mensual"}
BLS_2023 = {"url": "https://www.bls.gov/beta/nextgen/cpi/consumer-price-index-2023-10-12.htm", "title": "CPI September 2023",
            "content": "# Consumer Price Index - September 2023\n## CPI-U, 1-month changes, seasonally adjusted\n| May 2022 | 0.9% | 1.1% |"}
INTERANUAL = {"url": "https://ejemplo.com", "title": "IPC", "content": "En octubre de 2026 la inflación interanual fue 31,2 % y la variación anual 25 %."}


INDEC = {"url": "https://www.indec.gob.ar/ipc.pdf", "title": "IPC INDEC",
         "content": "Informe 2026. El nivel general del Índice de precios al consumidor registró un alza mensual de 2,2% "
                    "en octubre de 2026, y acumuló en el año una variación de 25,1%."}


class TestEleccionInflacion(unittest.TestCase):
    def test_periodo_despues_del_valor(self):
        dato = elegir_dato_inflacion([INDEC], 2026)
        self.assertEqual((dato["valor_mensual_pct"], dato["periodo"]), (2.2, "octubre de 2026"))

    def test_prefiere_el_ultimo_dato_mensual(self):
        dato = elegir_dato_inflacion([VEREDICTA], 2026)
        self.assertEqual(dato["valor_mensual_pct"], 2.2)       # no el 2,90 "desde el 01/01/2026"
        self.assertEqual(dato["periodo"], "01/10/2026")

    def test_descarta_paginas_viejas(self):
        self.assertIsNone(elegir_dato_inflacion([BLS_2023], 2026))  # antes devolvía 0,9 % de mayo de 2022

    def test_descarta_datos_anuales(self):
        self.assertIsNone(elegir_dato_inflacion([INTERANUAL], 2026))

    def test_elige_entre_varias_paginas(self):
        self.assertEqual(elegir_dato_inflacion([BLS_2023, INTERANUAL, VEREDICTA], 2026)["url"], VEREDICTA["url"])


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# Control determinista: cada contrato se proyecta con la inflación de SU índice
# ---------------------------------------------------------------------------
from agents.analyst_agent import inflacion_incoherente  # noqa: E402
from agents.supervisor_agent import detectar_conflictos  # noqa: E402
from state import Contribution, DatosClausula, ResearchFinding  # noqa: E402
from tests.fakes import findings_cn001  # noqa: E402


def dato_inflacion(indice: str, valor: float) -> ResearchFinding:
    return ResearchFinding(contrato_id=None, afirmacion=f"{indice} {valor}%", cita_textual=f"{valor}%", fuente="x",
                           confianza=0.9, datos=DatosClausula(indice=indice, inflacion_mensual_pct=valor))


def proyeccion(precio: float, inflacion: float) -> dict:
    return {"nombre": "proyectar_costo", "salida": {"ok": True},
            "args": {"precio": precio, "suscriptores": 50_000, "ajuste": {"inflacion_mensual": inflacion, "frecuencia_meses": 6}}}


class TestIndiceDeInflacion(unittest.TestCase):
    def setUp(self):
        self.findings = findings_cn001() + [dato_inflacion("CPI", 0.3), dato_inflacion("IPC", 2.3)]  # CN-2026-001 ajusta por CPI

    def test_indice_correcto(self):
        self.assertEqual(inflacion_incoherente([proyeccion(1.2, 0.3)], self.findings), [])

    def test_ipc_en_un_contrato_cpi(self):
        r = inflacion_incoherente([proyeccion(1.2, 0.3), proyeccion(1.2, 2.3)], self.findings)
        self.assertEqual(r, ["CN-2026-001: se proyectó con 2.3% mensual, pero ajusta por CPI (0.3%)"])

    def test_precio_desconocido_no_se_controla(self):
        self.assertEqual(inflacion_incoherente([proyeccion(9.99, 2.3)], self.findings), [])

    def test_el_conflicto_vuelve_al_analista(self):
        state = {"research_findings": self.findings, "contributions": [
            Contribution(agent="investigador", step=1, summary="s"),
            Contribution(agent="analista", step=2, summary="s", data={"inflacion_incoherente": ["CN-2026-001: ..."]})]}
        conflictos = detectar_conflictos(state)
        self.assertEqual([c.agente for c in conflictos], ["analista"])
        self.assertIn("índice", conflictos[0].instruccion)


class TestFaltantesDelAnalista(unittest.TestCase):
    def test_contrato_sin_ajuste_no_es_faltante(self):
        from agents.analyst_agent import faltantes_del_llm
        sin_ajuste = ResearchFinding(contrato_id="CN-2026-004", afirmacion="Precio fijo.", cita_textual="precio fijo", fuente="CN-2026-004 §5",
                                     confianza=1, datos=DatosClausula(tiene_ajuste=False))
        reportados = ["CN-2026-004: sin mecanismo de ajuste, costo ajustado no calculable",
                      "CN-2026-008: falta indice (la §5 remite al Anexo I)",
                      "comentario suelto sin contrato"]
        self.assertEqual(faltantes_del_llm(reportados, [], [sin_ajuste]), ["CN-2026-008: falta indice (la §5 remite al Anexo I)"])
