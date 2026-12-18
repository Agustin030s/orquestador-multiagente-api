"""Estado compartido del orquestador: el ÚNICO canal de comunicación entre agentes.

Ningún agente llama a otro. Cada nodo lee el estado, hace su trabajo y
devuelve SOLO las claves que le corresponden; LangGraph las combina con el
estado usando el *reducer* de cada campo.

Los artefactos son modelos Pydantic: son el "contrato" entre agentes. Si un
agente produce algo mal formado, falla al construir el modelo y no contamina
el estado.
"""
import json
import operator
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field, field_validator

AgentName = Literal["investigador", "analista", "sintetizador", "validador"]
NextAgent = Literal["investigador", "analista", "sintetizador", "validador", "FINALIZAR"]
ESPECIALISTAS: tuple[str, ...] = ("investigador", "analista", "sintetizador")


def _ahora_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Artefactos
# ---------------------------------------------------------------------------
class Contribution(BaseModel):
    """Registro de QUIÉN aportó QUÉ y en qué paso. Es la base de la trazabilidad."""

    agent: str
    step: int
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=_ahora_utc)


class DatosClausula(BaseModel):
    """Valores estructurados de una cláusula (los usa el Analista para calcular).

    Es un modelo tipado y no un dict libre: la salida estructurada de Claude
    (json_schema) exige objetos con propiedades conocidas.
    """

    precio_por_suscriptor: float | None = None
    moneda: Literal["ARS", "USD"] | None = None
    minimo_suscriptores: int | None = None
    tiene_ajuste: bool | None = None
    indice: Literal["IPC", "CPI"] | None = None
    frecuencia_meses: int | None = None
    tope_pct: float | None = None
    # Solo en el hallazgo de inflación (lo arma el código, no el LLM).
    inflacion_mensual_pct: float | None = None
    periodo: str | None = None


class ResearchFinding(BaseModel):
    """Un hallazgo del Investigador, SIEMPRE con su cita textual y su fuente."""

    contrato_id: str | None = Field(description="Ej. CN-2026-003. None si es un dato externo (inflación).")
    proveedor: str | None = None
    afirmacion: str = Field(description="Qué se afirma, en una oración.")
    cita_textual: str = Field(description="Fragmento COPIADO LITERALMENTE de la fuente.")
    fuente: str = Field(description="Ej. 'CN-2026-003 §5', 'CN-2026-008 Anexo I' o una URL.")
    confianza: float = Field(description="De 0 a 1.")
    datos: DatosClausula = Field(default_factory=DatosClausula)

    # Se acota en código en vez de usar Field(ge=0, le=1): la salida
    # estructurada de Claude no admite restricciones numéricas en el schema.
    @field_validator("confianza")
    @classmethod
    def _acotar(cls, v: float) -> float:
        return min(1.0, max(0.0, v))


class AnalysisResult(BaseModel):
    """Un número calculado por una herramienta del Analista (nunca por el LLM)."""

    metrica: str = Field(description="Ej. 'costo_12m_con_ajuste'.")
    valor: float
    unidad: str = Field(description="Ej. 'USD', 'ARS', '%', 'posición'.")
    formula: str
    inputs: list[str] = Field(description="Fuentes de los findings usados, ej. ['CN-2026-003 §4', 'CN-2026-003 §5'].")
    supuestos: list[str]
    contrato_id: str | None = None
    aplica_ajuste: bool | None = None


class ValidationReport(BaseModel):
    passed: bool
    scores: dict[str, int] = Field(default_factory=dict)  # completitud, grounding, coherencia, claridad
    issues: list[str] = Field(default_factory=list)
    agent_to_refine: AgentName | None = None
    feedback: str = ""
    # Huella de la respuesta evaluada: si el sintetizador escribe otra, este
    # reporte ya no aplica (evita aprobar una respuesta que nadie validó).
    answer_id: str = ""


class SupervisorDecision(BaseModel):
    """Salida estructurada del Supervisor."""

    next_agent: NextAgent
    instruction: str = Field(description="Instrucción ESPECÍFICA y accionable para el agente elegido.")
    reasoning: str = Field(description="Por qué se elige ese agente (1 o 2 oraciones).")


# ---------------------------------------------------------------------------
# Reducers
# ---------------------------------------------------------------------------
def merge_counts(actual: dict[str, int] | None, nuevo: dict[str, int] | None) -> dict[str, int]:
    """Suma los contadores por clave: {'investigador': 1} + {'investigador': 1} = {'investigador': 2}.

    Así un nodo devuelve solo el INCREMENTO ({'analista': 1}) sin leer ni
    reescribir el diccionario entero, y no pisa los contadores de otros agentes.
    """
    resultado = dict(actual or {})
    for agente, n in (nuevo or {}).items():
        resultado[agente] = resultado.get(agente, 0) + n
    return resultado


class OrchestratorState(MessagesState):
    """Estado del grafo. `messages` (heredado) usa el reducer add_messages.

    Reducers:
    - operator.add en las listas: cada nodo devuelve SOLO lo nuevo y LangGraph
      lo concatena. Nadie puede borrar ni reescribir lo que aportó otro agente
      (registro de solo agregado), y dos nodos en paralelo no se pisan.
    - merge_counts: suma contadores (ver arriba).
    - Sin reducer (último valor gana): campos que tienen UN solo dueño
      (next_agent lo escribe el supervisor, final_answer el sintetizador...).
    """

    task: str
    next_agent: NextAgent | None
    current_instruction: str
    contributions: Annotated[list[Contribution], operator.add]
    research_findings: Annotated[list[ResearchFinding], operator.add]
    analysis_results: Annotated[list[AnalysisResult], operator.add]
    final_answer: str | None
    validation: ValidationReport | None
    revision_counts: Annotated[dict[str, int], merge_counts]
    step_count: int
    task_completed: bool


def estado_inicial(task: str) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content=task)],
        "task": task,
        "next_agent": None,
        "current_instruction": "",
        "contributions": [],
        "research_findings": [],
        "analysis_results": [],
        "final_answer": None,
        "validation": None,
        "revision_counts": {},
        "step_count": 0,
        "task_completed": False,
    }


# ---------------------------------------------------------------------------
# Contexto mínimo por agente
# ---------------------------------------------------------------------------
def ultima_contribucion(state: dict, agent: str) -> Contribution | None:
    return next((c for c in reversed(state.get("contributions") or []) if c.agent == agent), None)


def _findings_json(findings: list[ResearchFinding]) -> str:
    return json.dumps([f.model_dump(exclude_none=True) for f in findings], ensure_ascii=False, indent=1)


def _results_json(results: list[AnalysisResult]) -> str:
    return json.dumps([r.model_dump(exclude_none=True) for r in results], ensure_ascii=False, indent=1)


def context_for(state: dict, agent: str) -> str:
    """Arma el contexto MÍNIMO que necesita cada especialista.

    NO se pasa `messages` (el historial crudo de todos los agentes). Pasar
    todo produce "contaminación de contexto": el agente se distrae con
    razonamientos ajenos, repite trabajo, gasta tokens y hasta copia errores
    de otro. Cada uno recibe la tarea, la instrucción concreta del supervisor
    y SOLO los artefactos que necesita para su parte.
    """
    partes = [
        f"CONSULTA ORIGINAL DEL USUARIO:\n{state.get('task', '')}",
        f"INSTRUCCIÓN DEL SUPERVISOR PARA VOS:\n{state.get('current_instruction') or '(sin instrucción)'}",
    ]
    validacion: ValidationReport | None = state.get("validation")
    if validacion and not validacion.passed and validacion.agent_to_refine == agent:
        partes.append(f"CORRECCIONES QUE PIDIÓ EL VALIDADOR:\n{validacion.feedback}\n- " + "\n- ".join(validacion.issues))

    findings: list[ResearchFinding] = state.get("research_findings") or []
    results: list[AnalysisResult] = state.get("analysis_results") or []

    if agent == "investigador":
        # Solo un índice de lo ya encontrado, para no repetir búsquedas.
        if findings:
            ya = sorted({f.fuente for f in findings})
            partes.append("FUENTES YA CUBIERTAS POR HALLAZGOS PREVIOS:\n" + ", ".join(ya))
        analista = ultima_contribucion(state, "analista")
        if analista and analista.data.get("datos_faltantes"):
            partes.append("DATOS QUE LE FALTAN AL ANALISTA:\n- " + "\n- ".join(analista.data["datos_faltantes"]))
    elif agent == "analista":
        partes.append(f"HALLAZGOS DEL INVESTIGADOR (tu única fuente de datos):\n{_findings_json(findings)}")
        if results:
            partes.append(f"RESULTADOS QUE YA CALCULASTE ANTES:\n{_results_json(results)}")
    elif agent == "sintetizador":
        partes.append(f"HALLAZGOS (research_findings):\n{_findings_json(findings)}")
        partes.append(f"RESULTADOS CALCULADOS (analysis_results):\n{_results_json(results)}")
    else:
        raise ValueError(f"Agente sin contexto definido: {agent}")
    return "\n\n".join(partes)
