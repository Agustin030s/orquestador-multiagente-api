"""El grafo completo con LLMs simulados: flujos y garantías de parada.

Corren el bucle ReAct REAL y las herramientas REALES que no necesitan keys
(obtener_contrato, inflación simulada, calculadoras). Solo el LLM es falso.
"""
import asyncio
import dataclasses
import os
import unittest
from unittest import mock

from config import Settings
from graph import build_graph, crear_checkpointer
from llm import LLMs
from state import estado_inicial
from tests.fakes import (
    RESPUESTA_OK, FakeLLM, es_inicio, estructurado_base, responder_analista, responder_investigador, supervisor_guionado,
)
from langchain_core.messages import AIMessage
from agents.validator_agent import JuicioLLM


def llms_simulados(supervisor: FakeLLM, completo=lambda: True) -> LLMs:
    estructurado = estructurado_base(completo)
    return LLMs(
        supervisor=supervisor,
        investigador=FakeLLM(responder=responder_investigador, estructurado=estructurado),
        analista=FakeLLM(responder=responder_analista(completo), estructurado=estructurado),
        sintetizador=FakeLLM(responder=lambda m: AIMessage(content=RESPUESTA_OK)),
        juez=FakeLLM(estructurado=estructurado),
    )


@mock.patch.dict(os.environ, {"TAVILY_API_KEY": ""})  # inflación siempre desde la fuente simulada
class TestGrafo(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # El modo debug de asyncio avisa de callbacks "lentos" (>0.1 s): ruido en los tests.
        asyncio.get_running_loop().slow_callback_duration = 5

    def settings(self, **cambios) -> Settings:
        return dataclasses.replace(Settings(), **{"max_steps": 12, "max_revisions": 2, "recursion_limit": 25, **cambios})

    async def ejecutar(self, llms: LLMs, settings: Settings, demo: dict | None = None):
        app = build_graph(checkpointer=crear_checkpointer(), llms=llms, settings=settings)
        config = {"configurable": {"thread_id": "test", **(demo or {})}, "recursion_limit": settings.recursion_limit}
        recorrido = []
        async for chunk in app.astream(estado_inicial("¿Cuánto costará StreamVista en 12 meses?"), config, stream_mode="updates"):
            recorrido += list(chunk)
        return recorrido, (await app.aget_state(config)).values

    def especialistas(self, recorrido):
        return [n for n in recorrido if n != "supervisor"]

    async def test_flujo_feliz_completo(self):
        llms = llms_simulados(supervisor_guionado(["investigador", "analista", "sintetizador"]))
        recorrido, final = await self.ejecutar(llms, self.settings())
        self.assertEqual(self.especialistas(recorrido), ["investigador", "analista", "sintetizador", "validador"])
        self.assertTrue(final["validation"].passed)
        self.assertTrue(final["task_completed"])
        self.assertEqual(final["final_answer"], RESPUESTA_OK)
        # Grounding: findings verificados (2 del contrato + 1 de inflación armado por código).
        self.assertEqual(len(final["research_findings"]), 3)
        self.assertEqual(len(final["analysis_results"]), 2)
        # Trazabilidad: cada agente dejó su aporte.
        self.assertEqual({c.agent for c in final["contributions"]},
                         {"supervisor", "investigador", "analista", "sintetizador", "validador"})
        self.assertEqual(final["revision_counts"], {})

    async def test_refinamiento_por_datos_faltantes(self):
        """1.ª pasada del analista: faltan datos -> el supervisor reenvía al investigador
        aunque el LLM haya propuesto otra cosa (guardrail de conflicto)."""
        corridas = {"analista": 0}

        def completo():  # la 1.ª corrida del analista no tiene índice ni frecuencia
            return corridas["analista"] > 1

        llms = llms_simulados(supervisor_guionado(["investigador", "analista", "sintetizador", "analista", "sintetizador"]), completo)
        responder = llms.analista.responder

        def contar_corridas(mensajes):
            if es_inicio(mensajes):
                corridas["analista"] += 1
            return responder(mensajes)

        llms.analista.responder = contar_corridas
        recorrido, final = await self.ejecutar(llms, self.settings())
        self.assertEqual(self.especialistas(recorrido)[:4], ["investigador", "analista", "investigador", "analista"])
        self.assertEqual(final["revision_counts"].get("investigador"), 1)
        conflictos = [c for c in final["contributions"] if c.data.get("conflicto")]
        self.assertEqual(len(conflictos), 1)
        self.assertIn("obtener_contrato", conflictos[0].summary)
        self.assertTrue(final["validation"].passed)

    async def test_corte_por_max_steps(self):
        llms = llms_simulados(supervisor_guionado(["investigador"]))  # el LLM insiste siempre
        recorrido, final = await self.ejecutar(llms, self.settings(max_steps=4, max_revisions=10))
        self.assertEqual(final["step_count"], 5)  # 4 pasos + el que finaliza
        self.assertEqual(self.especialistas(recorrido), ["investigador"] * 3 + ["sintetizador"])
        self.assertTrue(final["final_answer"])
        self.assertTrue(final["task_completed"])
        notas = [n for c in final["contributions"] for n in c.data.get("guardrails") or []]
        self.assertTrue(any("ADVERTENCIA" in n for n in notas))

    async def test_corte_por_max_revisions(self):
        llms = llms_simulados(supervisor_guionado(["investigador"]))  # el LLM insiste siempre
        recorrido, final = await self.ejecutar(llms, self.settings(max_revisions=2))
        self.assertEqual(self.especialistas(recorrido).count("investigador"), 3)  # 1 + 2 revisiones
        self.assertEqual(final["revision_counts"]["investigador"], 2)
        self.assertIn("sintetizador", self.especialistas(recorrido))  # se siguió con la cadena
        self.assertTrue(final["task_completed"])
        self.assertLessEqual(final["step_count"], 12)

    async def test_juez_rechaza_por_grounding_y_se_refina(self):
        estructurado = estructurado_base()
        notas = iter([2, 5])  # primera respuesta: grounding 2; la corregida: 5

        def juez(schema, entrada):
            if schema is not JuicioLLM:
                return estructurado(schema, entrada)
            g = next(notas)
            return JuicioLLM(completitud=5, grounding=g, coherencia=5, claridad=5,
                             issues=[] if g == 5 else ["Afirmación sin respaldo"],
                             agent_to_refine="ninguno" if g == 5 else "sintetizador", feedback="Quitá lo no respaldado.")

        redacciones = iter([RESPUESTA_OK, RESPUESTA_OK + "\n\nTodos los valores salen de proyectar_costo."])
        llms = llms_simulados(supervisor_guionado(["investigador", "analista", "sintetizador"]))
        llms = dataclasses.replace(llms, juez=FakeLLM(estructurado=juez),
                                   sintetizador=FakeLLM(responder=lambda m: AIMessage(content=next(redacciones))))
        recorrido, final = await self.ejecutar(llms, self.settings(min_judge_score=3, min_grounding_score=4))
        validaciones = [c for c in final["contributions"] if c.agent == "validador"]
        self.assertIn("bajo umbral: grounding 2 < 4", validaciones[0].summary)
        self.assertTrue(final["validation"].passed)
        self.assertEqual(final["revision_counts"], {"sintetizador": 1})

    async def test_validacion_fallida_y_refinamiento_del_sintetizador(self):
        llms = llms_simulados(supervisor_guionado(["investigador", "analista", "sintetizador"]))
        recorrido, final = await self.ejecutar(llms, self.settings(), demo={"demo_omitir_citas": True})
        validaciones = [c for c in final["contributions"] if c.agent == "validador"]
        self.assertTrue(validaciones[0].summary.startswith("RECHAZADA"))
        self.assertTrue(final["validation"].passed)
        self.assertEqual(final["revision_counts"], {"sintetizador": 1})
        self.assertEqual(self.especialistas(recorrido)[-4:], ["sintetizador", "validador", "sintetizador", "validador"])


if __name__ == "__main__":
    unittest.main()
