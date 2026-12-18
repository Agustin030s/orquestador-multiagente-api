"""Reducers del estado y contexto mínimo por agente."""
import unittest

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from state import (
    Contribution, OrchestratorState, ResearchFinding, ValidationReport, context_for, estado_inicial, merge_counts,
)
from tests.fakes import findings_cn001, resultados_cn001


class TestReducers(unittest.TestCase):
    def test_merge_counts_suma_por_clave(self):
        self.assertEqual(merge_counts({"investigador": 1}, {"investigador": 1, "analista": 1}),
                         {"investigador": 2, "analista": 1})
        self.assertEqual(merge_counts(None, {"x": 1}), {"x": 1})
        self.assertEqual(merge_counts({"x": 1}, {}), {"x": 1})

    def test_nodos_en_paralelo_acumulan_sin_pisarse(self):
        """Dos nodos que corren EN EL MISMO paso escriben contributions y
        revision_counts: los reducers combinan ambos aportes."""
        def nodo(nombre):
            def f(state):
                return {"contributions": [Contribution(agent=nombre, step=1, summary=f"aporte de {nombre}")],
                        "revision_counts": {"investigador": 1}}
            return f

        g = StateGraph(OrchestratorState)
        g.add_node("a", nodo("a"))
        g.add_node("b", nodo("b"))
        g.add_edge(START, "a")
        g.add_edge(START, "b")
        g.add_edge("a", END)
        g.add_edge("b", END)
        final = g.compile().invoke(estado_inicial("tarea"))
        self.assertEqual(sorted(c.agent for c in final["contributions"]), ["a", "b"])
        self.assertEqual(final["revision_counts"], {"investigador": 2})

    def test_contribution_tiene_timestamp_utc(self):
        c = Contribution(agent="x", step=1, summary="s")
        self.assertTrue(c.timestamp.endswith("+00:00"))

    def test_confianza_se_acota(self):
        f = ResearchFinding(contrato_id="CN-2026-001", afirmacion="a", cita_textual="c", fuente="CN-2026-001 §5", confianza=7)
        self.assertEqual(f.confianza, 1.0)


class TestContextFor(unittest.TestCase):
    SECRETO = "RAZONAMIENTO_INTERNO_QUE_NO_DEBE_FILTRARSE"

    def estado(self):
        s = estado_inicial("¿Cuánto cuesta StreamVista?")
        s["messages"] += [AIMessage(content=self.SECRETO, name="analista") for _ in range(50)]
        s["current_instruction"] = "Buscá la cláusula 5 de CN-2026-001"
        s["research_findings"] = findings_cn001()
        s["analysis_results"] = resultados_cn001()
        s["contributions"] = [Contribution(agent="analista", step=2, summary="faltan datos",
                                           data={"datos_faltantes": ["CN-2026-008: falta indice"]})]
        return s

    def test_no_pasa_el_historial_completo(self):
        s = self.estado()
        for agente in ("investigador", "analista", "sintetizador"):
            contexto = context_for(s, agente)
            self.assertNotIn(self.SECRETO, contexto, agente)
            self.assertIn("Buscá la cláusula 5 de CN-2026-001", contexto)
            self.assertIn("¿Cuánto cuesta StreamVista?", contexto)

    def test_cada_agente_recibe_solo_lo_suyo(self):
        s = self.estado()
        inv, ana, sin = (context_for(s, a) for a in ("investigador", "analista", "sintetizador"))
        self.assertIn("CN-2026-008: falta indice", inv)       # el investigador ve qué falta
        self.assertNotIn("costo_12m_con_ajuste", inv)          # pero no los cálculos
        self.assertIn("StreamVista USD 1.20", ana)             # el analista ve las citas
        self.assertIn("costo_12m_con_ajuste", sin)             # el sintetizador ve todo el material

    def test_incluye_feedback_del_validador_solo_al_agente_a_refinar(self):
        s = self.estado()
        s["validation"] = ValidationReport(passed=False, issues=["falta cita"], agent_to_refine="sintetizador", feedback="Citá CN-2026-001")
        self.assertIn("Citá CN-2026-001", context_for(s, "sintetizador"))
        self.assertNotIn("Citá CN-2026-001", context_for(s, "analista"))


if __name__ == "__main__":
    unittest.main()
