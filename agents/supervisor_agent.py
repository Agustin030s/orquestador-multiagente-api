"""Supervisor: el cerebro de la topología jerárquica.

En cada turno:
1. Arma un RESUMEN estructurado del estado (no el historial crudo).
2. Paradas duras en código (sin gastar LLM): validación aprobada, límite de pasos
   y "hay respuesta nueva sin validar".
3. Si no aplica ninguna, el LLM (Sonnet) elige el próximo agente con una
   instrucción concreta, guiado por una rúbrica de suficiencia.
4. GUARDRAILS DETERMINISTAS: el código corrige la decisión del LLM si viola una
   regla (orden imposible, agente sin revisiones, conflicto sin resolver,
   terminar sin validar). El LLM puede equivocarse; las reglas de parada no.

Así el sistema siempre termina: MAX_STEPS y MAX_REVISIONS acotan el bucle, y
el recursion_limit del grafo queda como última red de seguridad.
"""
import json
import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config import Settings
from llm import salida_estructurada
from state import ESPECIALISTAS, Contribution, SupervisorDecision, ultima_contribucion
from agents.validator_agent import answer_id

logger = logging.getLogger(__name__)

REGLA_PRECEDENCIA = "texto del contrato > resultado calculado > redacción del LLM"

SYSTEM_PROMPT = """Sos el SUPERVISOR de una mesa de análisis de contratos de ConectaNet S.A. No hacés el
trabajo: decidís QUIÉN trabaja a continuación y le das una instrucción ESPECÍFICA.

Agentes:
- investigador: busca cláusulas en los contratos (con cita textual) y el dato de inflación (IPC/CPI).
- analista: calcula ajustes, proyecciones y rankings con herramientas (nunca inventa números).
- sintetizador: redacta la respuesta final citando fuentes (solo con hallazgos y resultados).
- validador: controla la respuesta (reglas + juez). Siempre antes de terminar.
- FINALIZAR: solo cuando la validación aprobó la respuesta actual.

Rúbrica de suficiencia:
- Investigación: ¿hay hallazgos con cita textual para CADA contrato relevante? ¿Hay dato de
  inflación con fecha si hay que calcular ajustes?
- Análisis: ¿hay un cálculo para CADA contrato con ajuste? ¿Están declarados los supuestos?
  ¿Quedaron datos faltantes? (si sí, vuelve el investigador a verificar con obtener_contrato)
División del trabajo: la COMPLETITUD de los datos de cada contrato (índice, frecuencia, tope...) la
verifica el analista con validar_datos_contrato. Si hay hallazgos de cada contrato relevante, pasá al
analista: no reenvíes al investigador por sospechas; se lo reenvía cuando el analista reporta faltantes.
- Síntesis: ¿responde TODAS las partes de la pregunta? ¿Cita las fuentes?
Instrucciones al analista: decí QUÉ calcular, no con qué números. No fijes valores de inflación: cada
contrato usa la de SU índice (IPC para ARS, CPI para USD) y eso lo toma el analista de los hallazgos.
Orden típico: investigador -> analista -> sintetizador -> validador -> FINALIZAR.
Si la consulta no requiere cálculos (o no hay contratos relevantes), saltá el analista.
Si la validación falló, volvé al agente indicado con una instrucción de refinamiento precisa.
Si el investigador informa que no hay información (ej. un proveedor sin contrato), no lo reenvíes:
pasá al sintetizador para que lo diga claramente.
No vuelvas a un agente sin revisiones disponibles. Precedencia ante conflictos: """ + REGLA_PRECEDENCIA + "."


# ---------------------------------------------------------------------------
# Lectura del estado
# ---------------------------------------------------------------------------
def _indice_ultima(state: dict, agentes: tuple[str, ...]) -> int:
    contribuciones = state.get("contributions") or []
    return max((i for i, c in enumerate(contribuciones) if c.agent in agentes), default=-1)


def trabajo_nuevo_tras_sintesis(state: dict) -> bool:
    """¿Hubo investigación o análisis DESPUÉS de la última redacción?"""
    return _indice_ultima(state, ("investigador", "analista")) > _indice_ultima(state, ("sintetizador",))


def respuesta_validada(state: dict) -> bool:
    """¿El último ValidationReport corresponde a la respuesta ACTUAL?"""
    v = state.get("validation")
    return bool(state.get("final_answer")) and v is not None and v.answer_id == answer_id(state.get("final_answer"))


def ya_actuo(state: dict, agente: str) -> bool:
    return ultima_contribucion(state, agente) is not None


def disponible(state: dict, agente: str, settings: Settings) -> bool:
    """Un especialista que ya actuó solo puede volver si le quedan revisiones."""
    if agente not in ESPECIALISTAS or not ya_actuo(state, agente):
        return True
    return (state.get("revision_counts") or {}).get(agente, 0) < settings.max_revisions


@dataclass
class Conflicto:
    clave: str
    descripcion: str
    agente: str
    instruccion: str


def detectar_conflictos(state: dict) -> list[Conflicto]:
    """Conflictos entre agentes que todavía no se intentaron resolver."""
    ya_registrados = {
        c.data.get("conflicto") for c in state.get("contributions") or [] if c.agent == "supervisor" and c.data.get("conflicto")
    }
    conflictos: list[Conflicto] = []

    # a) El Analista marcó datos faltantes y el Investigador no volvió a buscar después.
    analista = ultima_contribucion(state, "analista")
    if analista and analista.data.get("datos_faltantes") and _indice_ultima(state, ("analista",)) > _indice_ultima(state, ("investigador",)):
        faltantes = analista.data["datos_faltantes"]
        conflictos.append(Conflicto(
            clave="faltantes:" + "|".join(sorted(faltantes)),
            descripcion=f"El analista no pudo calcular por datos faltantes: {'; '.join(faltantes)}",
            agente="investigador",
            instruccion="Verificá con obtener_contrato el texto COMPLETO (incluidos anexos) de estos contratos y "
                        "extraé el dato que falta, con cita textual: " + "; ".join(faltantes),
        ))

    # b) Hallazgos contradictorios entre sí (con ajuste / sin ajuste).
    por_contrato: dict[str, set[bool]] = {}
    for f in state.get("research_findings") or []:
        if f.contrato_id and f.datos.tiene_ajuste is not None:
            por_contrato.setdefault(f.contrato_id, set()).add(f.datos.tiene_ajuste)
    for cid, valores in sorted(por_contrato.items()):
        if len(valores) > 1:
            conflictos.append(Conflicto(
                clave=f"contradiccion_hallazgos:{cid}",
                descripcion=f"{cid}: hay hallazgos que dicen 'con ajuste' y otros 'sin ajuste'",
                agente="investigador",
                instruccion=f"Leé {cid} completo con obtener_contrato y determiná si tiene ajuste de precio "
                            "(revisá la cláusula 5 y los anexos). Citá el texto exacto.",
            ))

    # c) El analista proyectó con la inflación de OTRO índice (ej. IPC en un contrato CPI).
    if analista and analista.data.get("inflacion_incoherente"):
        detalle = analista.data["inflacion_incoherente"]
        conflictos.append(Conflicto(
            clave="inflacion:" + "|".join(sorted(detalle)),
            descripcion="El analista proyectó con la inflación de otro índice: " + "; ".join(detalle),
            agente="analista",
            instruccion="Recalculá estos contratos con la inflación del índice que fija SU cláusula (IPC o CPI, "
                        "según el hallazgo): " + "; ".join(detalle) + ". El texto del contrato manda sobre cualquier instrucción.",
        ))

    # d) El análisis contradice al texto del contrato: manda el texto.
    for r in state.get("analysis_results") or []:
        if r.contrato_id and r.aplica_ajuste and por_contrato.get(r.contrato_id) == {False}:
            conflictos.append(Conflicto(
                clave=f"analisis_vs_texto:{r.contrato_id}",
                descripcion=f"{r.contrato_id}: el análisis aplicó ajuste pero el contrato dice que NO ajusta",
                agente="analista",
                instruccion=f"Recalculá {r.contrato_id} SIN ajuste: el texto del contrato manda sobre el cálculo.",
            ))
            break
    return [c for c in conflictos if c.clave not in ya_registrados]


def resumen_estado(state: dict, settings: Settings) -> str:
    """Resumen estructurado (no el historial crudo) para que el LLM decida."""
    findings = state.get("research_findings") or []
    results = state.get("analysis_results") or []
    v = state.get("validation")
    revisiones = state.get("revision_counts") or {}
    resumen: dict[str, Any] = {
        "tarea": state.get("task"),
        "paso_actual": f"{state.get('step_count', 0) + 1} de {settings.max_steps}",
        "aportes": [f"[paso {c.step}] {c.agent}: {c.summary}" for c in state.get("contributions") or [] if c.agent != "supervisor"],
        "hallazgos_por_fuente": sorted({f.fuente for f in findings}),
        "contratos_con_hallazgo": sorted({f.contrato_id for f in findings if f.contrato_id}),
        "dato_inflacion": [f.afirmacion for f in findings if f.contrato_id is None],
        "contratos_calculados": sorted({r.contrato_id for r in results if r.contrato_id}),
        "datos_faltantes_del_analista": (ultima_contribucion(state, "analista").data.get("datos_faltantes")
                                         if ultima_contribucion(state, "analista") else []),
        "hay_respuesta": bool(state.get("final_answer")),
        "trabajo_nuevo_desde_la_ultima_respuesta": trabajo_nuevo_tras_sintesis(state) if state.get("final_answer") else None,
        "ultima_validacion": None if v is None else {
            "aprobada": v.passed, "corresponde_a_la_respuesta_actual": respuesta_validada(state),
            "problemas": v.issues, "agente_a_refinar": v.agent_to_refine, "feedback": v.feedback, "scores": v.scores,
        },
        "revisiones": {a: f"{revisiones.get(a, 0)}/{settings.max_revisions}" for a in ESPECIALISTAS},
        "agentes_sin_revisiones": [a for a in ESPECIALISTAS if not disponible(state, a, settings)],
    }
    return json.dumps(resumen, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------------------
# Decisiones deterministas
# ---------------------------------------------------------------------------
def _siguiente_en_cadena(state: dict, settings: Settings) -> str:
    """Lo que corresponde cuando el agente elegido no puede actuar."""
    if (not state.get("final_answer") or trabajo_nuevo_tras_sintesis(state)) and disponible(state, "sintetizador", settings):
        return "sintetizador"
    if state.get("final_answer") and not respuesta_validada(state):
        return "validador"
    v = state.get("validation")
    if v and not v.passed and v.agent_to_refine and disponible(state, v.agent_to_refine, settings):
        return v.agent_to_refine
    return "FINALIZAR"


def decision_forzada(state: dict, paso: int, settings: Settings) -> tuple[SupervisorDecision, str] | None:
    """Paradas duras: se deciden en código, sin consultar al LLM."""
    v = state.get("validation")
    if respuesta_validada(state) and v.passed:
        return SupervisorDecision(next_agent="FINALIZAR", instruction="", reasoning="La validación aprobó la respuesta actual."), "validacion_aprobada"
    if paso >= settings.max_steps:
        hay_respuesta = bool(state.get("final_answer"))
        if paso == settings.max_steps and (not hay_respuesta or trabajo_nuevo_tras_sintesis(state)) and disponible(state, "sintetizador", settings):
            return SupervisorDecision(
                next_agent="sintetizador",
                instruction="Se alcanzó el límite de pasos: redactá la mejor respuesta posible con lo que hay y "
                            "aclarás qué quedó sin resolver.",
                reasoning=f"Límite de pasos ({settings.max_steps}): se sintetiza con lo disponible.",
            ), "max_steps"
        return SupervisorDecision(
            next_agent="FINALIZAR", instruction="",
            reasoning=f"Límite de pasos ({settings.max_steps}) alcanzado: se termina con advertencia.",
        ), "max_steps"
    if state.get("final_answer") and not respuesta_validada(state) and not trabajo_nuevo_tras_sintesis(state):
        return SupervisorDecision(
            next_agent="validador", instruction="Validá la respuesta actual.",
            reasoning="Hay una respuesta nueva sin validar: siempre se valida antes de terminar.",
        ), "validar_antes_de_terminar"
    return None


def aplicar_guardrails(
    propuesta: SupervisorDecision, state: dict, settings: Settings, conflictos: list[Conflicto]
) -> tuple[SupervisorDecision, list[str]]:
    """Corrige la decisión del LLM si viola una regla. Devuelve (decisión final, notas)."""
    destino, instruccion, notas = propuesta.next_agent, propuesta.instruction, []

    def cambiar(nuevo: str, motivo: str, nueva_instruccion: str | None = None) -> None:
        nonlocal destino, instruccion
        if nuevo != destino:
            notas.append(f"{destino} -> {nuevo}: {motivo}")
            destino = nuevo
            if nueva_instruccion is not None:
                instruccion = nueva_instruccion

    # 1. Conflictos pendientes: se resuelven primero (precedencia: el texto manda).
    for c in conflictos:
        if disponible(state, c.agente, settings):
            if destino != c.agente:
                cambiar(c.agente, f"conflicto pendiente ({c.descripcion})", c.instruccion)
            elif c.instruccion not in instruccion:
                instruccion = f"{instruccion}\n{c.instruccion}".strip()
            break

    # 2. Orden imposible.
    v = state.get("validation")
    if destino == "analista" and not state.get("research_findings"):
        cambiar("investigador", "no hay hallazgos para analizar")
    if destino == "validador" and not state.get("final_answer"):
        cambiar("sintetizador", "no hay respuesta para validar")
    if destino == "validador" and respuesta_validada(state):
        siguiente = "sintetizador" if trabajo_nuevo_tras_sintesis(state) else (v.agent_to_refine or "FINALIZAR")
        cambiar(siguiente, "validar dos veces la misma respuesta no cambia el resultado", v.feedback or instruccion)
    if destino == "FINALIZAR":
        if not state.get("final_answer"):
            cambiar("sintetizador", "no se puede terminar sin respuesta")
        elif not respuesta_validada(state):
            cambiar("validador", "siempre se valida antes de terminar")
        elif not v.passed and v.agent_to_refine and disponible(state, v.agent_to_refine, settings):
            cambiar(v.agent_to_refine, "la validación falló y quedan revisiones", v.feedback)

    # 3. Reintentar una búsqueda que ya volvió vacía no cambia el resultado
    #    (caso típico: un proveedor sin contrato). Se sigue con lo que hay.
    investigador = ultima_contribucion(state, "investigador")
    if destino == "investigador" and investigador and investigador.data.get("sin_resultados") and not conflictos:
        cambiar(_siguiente_en_cadena(state, settings), "el investigador ya informó que no hay información para esta consulta")

    # 4. Límite de revisiones: ese agente no vuelve.
    if destino in ESPECIALISTAS and not disponible(state, destino, settings):
        cambiar(_siguiente_en_cadena(state, settings), f"{destino} agotó sus {settings.max_revisions} revisiones")
    if destino == "validador" and respuesta_validada(state):  # puede venir de la regla 3
        cambiar("FINALIZAR", "no quedan agentes para refinar")

    # 5. Corregir datos o cálculos ya no sirve si el sintetizador no puede volver a redactar:
    #    el cambio nunca llegaría a la respuesta y solo gastaría tokens.
    if destino in ("investigador", "analista") and state.get("final_answer") and not disponible(state, "sintetizador", settings):
        cambiar("FINALIZAR", "el sintetizador agotó sus revisiones: el cambio no llegaría a la respuesta")

    if destino == "FINALIZAR" and not (respuesta_validada(state) and v.passed):
        notas.append("ADVERTENCIA: se termina sin una validación aprobada.")
    return SupervisorDecision(next_agent=destino, instruction=instruccion, reasoning=propuesta.reasoning), notas


# ---------------------------------------------------------------------------
# Nodo
# ---------------------------------------------------------------------------
def crear_nodo_supervisor(llm: Any, settings: Settings):
    async def supervisor(state: dict) -> dict:
        paso = state.get("step_count", 0) + 1
        conflictos = detectar_conflictos(state)
        forzada = decision_forzada(state, paso, settings)
        if forzada:
            decision, regla = forzada
            propuesta_llm = None
            notas = [f"decisión determinista ({regla})"]
            if decision.next_agent == "FINALIZAR" and regla == "max_steps":
                notas.append("ADVERTENCIA: se termina por límite de pasos.")
        else:
            propuesta: SupervisorDecision = await salida_estructurada(llm, SupervisorDecision, settings).ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"ESTADO ACTUAL:\n{resumen_estado(state, settings)}\n\n¿Quién trabaja ahora?"),
            ])
            propuesta_llm = propuesta.model_dump()
            decision, notas = aplicar_guardrails(propuesta, state, settings, conflictos)

        destino = decision.next_agent
        # Cada conflicto queda registrado como aporte del supervisor, con su resolución.
        aportes = [
            Contribution(
                agent="supervisor", step=paso,
                summary=f"Conflicto: {c.descripcion}. Resolución: {c.agente} -> {c.instruccion}",
                data={"conflicto": c.clave, "regla_precedencia": REGLA_PRECEDENCIA, "resuelve": c.agente},
            )
            for c in conflictos if c.agente == destino
        ]
        aportes.append(Contribution(
            agent="supervisor", step=paso,
            summary=f"-> {destino}: {decision.reasoning}",
            data={"next_agent": destino, "instruccion": decision.instruction, "propuesta_llm": propuesta_llm, "guardrails": notas},
        ))
        # Volver a un especialista que ya actuó cuenta como una revisión.
        revision = {destino: 1} if destino in ESPECIALISTAS and ya_actuo(state, destino) else {}
        return {
            "next_agent": destino,
            "current_instruction": decision.instruction,
            "step_count": paso,
            "revision_counts": revision,
            "contributions": aportes,
            "task_completed": destino == "FINALIZAR",
            "messages": [AIMessage(content=f"[supervisor] -> {destino}: {decision.reasoning}", name="supervisor")],
        }

    return supervisor
