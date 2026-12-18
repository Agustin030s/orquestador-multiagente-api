"""LLMs simulados para testear el grafo SIN API keys.

FakeLLM imita lo justo de un chat model:
- invoke/ainvoke -> `responder(mensajes)` decide el AIMessage (con o sin tool_calls).
- bind_tools -> se devuelve a sí mismo (las herramientas REALES se ejecutan igual).
- with_structured_output(schema) -> `estructurado(schema, entrada)` devuelve el objeto.
"""
import itertools
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from agents.analyst_agent import SalidaAnalista
from agents.research_agent import SalidaInvestigador
from state import AnalysisResult, DatosClausula, ResearchFinding, SupervisorDecision
from tools.analysis_tools import AjusteInput, proyectar
from agents.validator_agent import JuicioLLM

_ids = itertools.count()


class FakeLLM(BaseChatModel):
    responder: Any = None
    estructurado: Any = None
    llamadas: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.llamadas += 1
        mensaje = self.responder(messages) if self.responder else AIMessage(content="ok")
        return ChatResult(generations=[ChatGeneration(message=mensaje)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeLLM":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        return RunnableLambda(lambda entrada: self.estructurado(schema, entrada))


def llamada(nombre: str, args: dict) -> dict:
    return {"name": nombre, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}


def es_inicio(mensajes: list[BaseMessage]) -> bool:
    """¿Es la primera llamada del bucle ReAct? (el último mensaje es el contexto humano)."""
    return isinstance(mensajes[-1], HumanMessage)


# ---------------------------------------------------------------------------
# Escenario base: contrato CN-2026-001 (StreamVista, USD 1.20, CPI semestral, tope 3%)
# ---------------------------------------------------------------------------
CITA_PRECIO = ("ConectaNet S.A. abonará a StreamVista USD 1.20 por suscriptor activo por mes, "
               "con un mínimo garantizado de 50.000 suscriptores mensuales.")
CITA_AJUSTE = "Cada ajuste tendrá un tope máximo del 3.0% respecto del precio vigente."
PROYECCION = proyectar(1.2, 50_000, 12, AjusteInput(inflacion_mensual=0.3, frecuencia_meses=6, tope_pct=3.0))


def findings_cn001() -> list[ResearchFinding]:
    return [
        ResearchFinding(contrato_id="CN-2026-001", proveedor="StreamVista", afirmacion="Precio USD 1.20, mínimo 50.000.",
                        cita_textual=CITA_PRECIO, fuente="CN-2026-001 §4", confianza=1,
                        datos=DatosClausula(precio_por_suscriptor=1.2, moneda="USD", minimo_suscriptores=50_000)),
        ResearchFinding(contrato_id="CN-2026-001", proveedor="StreamVista", afirmacion="Ajuste semestral por CPI, tope 3%.",
                        cita_textual=CITA_AJUSTE, fuente="CN-2026-001 §5", confianza=1,
                        datos=DatosClausula(tiene_ajuste=True, indice="CPI", frecuencia_meses=6, tope_pct=3.0)),
    ]


def resultados_cn001() -> list[AnalysisResult]:
    comunes = dict(formula="suma mensual de precio ajustado x suscriptores", inputs=["CN-2026-001 §4", "CN-2026-001 §5"],
                   supuestos=["suscriptores = mínimo garantizado", "inflación CPI constante 0.3% mensual"],
                   contrato_id="CN-2026-001", aplica_ajuste=True)
    return [
        AnalysisResult(metrica="costo_12m_con_ajuste", valor=PROYECCION["costo_proyectado"], unidad="USD", **comunes),
        AnalysisResult(metrica="incremento_pct", valor=PROYECCION["incremento_pct"], unidad="%", **comunes),
    ]


RESPUESTA_OK = (
    f"StreamVista (CN-2026-001) ajusta su precio semestralmente por CPI con un tope de 3.0% [CN-2026-001 §5]. "
    f"Con la inflación actual de 0.3% mensual [fuente: simulado://bls/cpi/2026-11, 2026-11], el costo a 12 meses "
    f"sería USD {PROYECCION['costo_proyectado']:,.2f} [CN-2026-001 §4], un incremento de {PROYECCION['incremento_pct']}% "
    f"[CN-2026-001 §5]. Supuesto: suscriptores = mínimo garantizado."
)


def responder_investigador(mensajes: list[BaseMessage]) -> AIMessage:
    if es_inicio(mensajes):
        return AIMessage(content="", tool_calls=[
            llamada("obtener_contrato", {"contrato_id": "CN-2026-001"}),
            llamada("buscar_indice_inflacion", {"indice": "CPI"}),
        ])
    return AIMessage(content="Encontré la cláusula de ajuste de CN-2026-001 y el CPI.")


def responder_analista(completo: Callable[[], bool] = lambda: True) -> Callable[[list[BaseMessage]], AIMessage]:
    def responder(mensajes: list[BaseMessage]) -> AIMessage:
        if not es_inicio(mensajes):
            return AIMessage(content="Cálculos listos.")
        datos = {"contrato_id": "CN-2026-001", "proveedor": "StreamVista", "precio_por_suscriptor": 1.2, "moneda": "USD",
                 "minimo_suscriptores": 50_000, "tiene_ajuste": True}
        if not completo():
            return AIMessage(content="", tool_calls=[llamada("validar_datos_contrato", datos)])  # sin índice ni frecuencia
        datos.update(indice="CPI", frecuencia_meses=6, tope_pct=3.0)
        return AIMessage(content="", tool_calls=[
            llamada("validar_datos_contrato", datos),
            llamada("proyectar_costo", {"precio": 1.2, "suscriptores": 50_000, "meses": 12,
                                        "ajuste": {"inflacion_mensual": 0.3, "frecuencia_meses": 6, "tope_pct": 3.0}}),
        ])
    return responder


def estructurado_base(completo: Callable[[], bool] = lambda: True) -> Callable[[Any, Any], Any]:
    def estructurado(schema: Any, entrada: Any) -> Any:
        if schema is SalidaInvestigador:
            return SalidaInvestigador(findings=findings_cn001(), resumen="CN-2026-001 con ajuste.", sin_resultados=False)
        if schema is SalidaAnalista:
            if not completo():
                return SalidaAnalista(resultados=[], datos_faltantes=["CN-2026-001: falta indice y frecuencia_meses"], resumen="Faltan datos.")
            return SalidaAnalista(resultados=resultados_cn001(), datos_faltantes=[], resumen="Proyección de CN-2026-001.")
        if schema is JuicioLLM:
            return JuicioLLM(completitud=5, grounding=5, coherencia=5, claridad=5, issues=[], agent_to_refine="ninguno", feedback="")
        raise AssertionError(f"Schema inesperado: {schema}")
    return estructurado


def supervisor_guionado(destinos: list[str]) -> FakeLLM:
    """Supervisor que propone los destinos de la lista en orden (y repite el último)."""
    pendientes = list(destinos)

    def estructurado(schema: Any, entrada: Any) -> SupervisorDecision:
        destino = pendientes.pop(0) if len(pendientes) > 1 else pendientes[0]
        return SupervisorDecision(next_agent=destino, instruction=f"Instrucción para {destino}", reasoning="guion de test")

    return FakeLLM(estructurado=estructurado)
