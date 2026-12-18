"""Human-in-the-loop: reglas de criticidad, nodos de aprobación/acción y /approve.

Dos puntos de control en el grafo, ambos resueltos por el MISMO nodo
`aprobacion_humana`:

    START -> estimar_costo -> [crítico?] -> aprobacion_humana (fase "presupuesto")
                                         -> supervisor -> ... -> FINALIZAR
    FINALIZAR -> proponer_accion -> [crítico?] -> aprobacion_humana (fase "final")
                                                 -> ejecutar_accion (solo si se aprobó)

Reglas de criticidad (is_critical):
1. el plan incluye una acción con efectos secundarios (registrar una solicitud
   de renegociación ante el proveedor);
2. el costo ESTIMADO del job supera HITL_COST_THRESHOLD_USD. Se estima ANTES
   de ejecutar a los especialistas: aprobar un gasto después de gastarlo no sirve;
3. el monto involucrado (ahorro de la acción, o el costo adicional por ajuste
   que informa la respuesta) supera HITL_AMOUNT_THRESHOLD_ARS.

La regla está en el CÓDIGO (aristas del grafo), no en el prompt: el supervisor
no puede saltarse la aprobación porque FINALIZAR siempre pasa por
proponer_accion, y ejecutar_accion solo es alcanzable desde aprobacion_humana.

Por qué el checkpointer es imprescindible: `interrupt()` corta la ejecución y
la pausa puede durar HORAS. El estado completo del grafo queda guardado en
Redis (thread_id = job_id); cuando llega la aprobación, cualquier worker, en
cualquier proceso y aunque la API se haya reiniciado, lo retoma con
`Command(resume=decisión)` desde ese mismo punto.
"""
import json
import logging
import re
import uuid
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.types import interrupt
from opentelemetry import trace
from pydantic import BaseModel, Field

from app.observability import costo_tokens, trazado
from app.schemas import Approval, ApprovalRequest, JobRecord, JobStatus, ahora_utc
from config import ApiSettings, Settings, get_api_settings
from state import Contribution
from tools.common import fallo, ok
from tools.search_tools import indice_contratos

logger = logging.getLogger(__name__)

FASE_PRESUPUESTO = "presupuesto"
FASE_FINAL = "final"

# ---------------------------------------------------------------------------
# Estimación de costo ANTES de ejecutar (regla 2)
# ---------------------------------------------------------------------------
# Tokens (entrada, salida) por rol para una consulta completa. El perfil "calculo"
# está calibrado con una corrida REAL del M6 (docs/ejemplo_traza.json: 10 contratos,
# con proyecciones y ranking). "consulta" (sin cálculos) es una estimación conservadora.
PERFILES_TOKENS: dict[str, dict[str, tuple[int, int]]] = {
    "calculo": {"supervisor": (20_000, 3_800), "especialista": (124_000, 29_000)},
    "consulta": {"supervisor": (9_000, 1_500), "especialista": (30_000, 6_000)},
}
RE_CALCULO = re.compile(r"cost|cuánt|cuant|proyect|calcul|compar|prioriz|renegoci|increment|monto|gast", re.I)
RE_CONTRATO = re.compile(r"CN-\d{4}-\d{3}", re.I)


def contratos_nombrados(texto: str) -> set[str]:
    """IDs de contrato mencionados (por ID o por nombre del proveedor)."""
    encontrados = {m.upper() for m in RE_CONTRATO.findall(texto)}
    for cid, datos in indice_contratos().items():
        if re.search(rf"(?<!\w){re.escape(datos['proveedor'])}(?!\w)", texto, flags=re.I):
            encontrados.add(cid)
    return encontrados


def estimar_costo_previo(task: str, settings: Settings) -> dict[str, Any]:
    """Heurística simple y auditable: perfil (¿hay cálculos?) x alcance (¿cuántos contratos?).

    Nombrar 1 proveedor reduce el trabajo (factor 0,4 por contrato, hasta 1).
    El resultado es un ORDEN DE MAGNITUD para decidir si pedir aprobación;
    el costo real queda después en JobRecord.usage y en Phoenix.
    """
    perfil = "calculo" if RE_CALCULO.search(task) else "consulta"
    nombrados = contratos_nombrados(task)
    factor = min(1.0, 0.4 * len(nombrados)) if nombrados else 1.0
    tokens, total, sin_precio = {}, 0.0, []
    for rol, (entrada, salida) in PERFILES_TOKENS[perfil].items():
        modelo = settings.modelos[rol]
        e, s = int(entrada * factor), int(salida * factor)
        costo = costo_tokens(modelo, e, s)
        if costo is None:
            sin_precio.append(modelo)
        tokens[modelo] = {
            "input_tokens": tokens.get(modelo, {}).get("input_tokens", 0) + e,
            "output_tokens": tokens.get(modelo, {}).get("output_tokens", 0) + s,
        }
        total += costo or 0.0
    return {
        "perfil": perfil,
        "contratos_nombrados": sorted(nombrados),
        "factor_alcance": factor,
        "tokens_estimados": tokens,
        "costo_usd": None if sin_precio else round(total, 4),
        "modelos_sin_precio": sin_precio,
    }


# ---------------------------------------------------------------------------
# Acción con efectos secundarios (regla 1)
# ---------------------------------------------------------------------------
# Se propone SOLO si el usuario la pide con un verbo de acción ("registrá / enviá /
# iniciá una solicitud de renegociación"). "¿Cuál conviene renegociar?" es una pregunta,
# no una orden: no dispara ninguna acción.
RE_ACCION = re.compile(r"\b(registr|envi|enví|inici|formaliz|tramit|gener|cre[aá])\w*\b.{0,80}renegoci", re.I | re.S)


def _resultados(state: dict, metrica: str) -> list[Any]:
    return [r for r in state.get("analysis_results") or [] if r.metrica == metrica and r.contrato_id]


def proponer_accion(state: dict) -> tuple[dict[str, Any] | None, str]:
    """Arma la acción a partir del ANÁLISIS (nunca del texto libre del LLM).

    Devuelve (acción o None, explicación). El contrato es el #1 del ranking de
    renegociación; si no hubo ranking, el único contrato calculado con ajuste o
    el único nombrado en la consulta.
    """
    task = state.get("task") or ""
    if not RE_ACCION.search(task):
        return None, "la consulta no pide ejecutar ninguna acción"
    ranking = _resultados(state, "posicion_renegociacion")
    con_ajuste = sorted({r.contrato_id for r in state.get("analysis_results") or [] if r.contrato_id and r.aplica_ajuste})
    if ranking:
        contrato = min(ranking, key=lambda r: r.valor).contrato_id
    elif len(con_ajuste) == 1:
        contrato = con_ajuste[0]
    elif len(nombrados := contratos_nombrados(task) & set(con_ajuste)) == 1:
        contrato = nombrados.pop()
    else:
        return None, "se pidió una solicitud de renegociación, pero el análisis no permite elegir UN contrato"

    adicional = next((r for r in _resultados(state, "costo_adicional_12m") if r.contrato_id == contrato), None)
    incremento = next((r for r in _resultados(state, "incremento_pct") if r.contrato_id == contrato), None)
    proveedor = indice_contratos().get(contrato, {}).get("proveedor", contrato)
    motivo = f"Renegociar la cláusula de ajuste de precio de {contrato} ({proveedor})"
    if adicional:
        motivo += f": el ajuste suma {adicional.valor:,.2f} {adicional.unidad} en 12 meses"
    if incremento:
        motivo += f" (+{incremento.valor}%)"
    accion = {
        "tipo": "registrar_solicitud_renegociacion",
        "contrato_id": contrato,
        "proveedor": proveedor,
        "motivo": motivo + ".",
        "ahorro_estimado": adicional.valor if adicional else None,
        "moneda": adicional.unidad if adicional else None,
        "fuentes": sorted(set(adicional.inputs)) if adicional else [],
    }
    return accion, f"acción propuesta para {contrato}"


# ---------------------------------------------------------------------------
# Monto involucrado (regla 3)
# ---------------------------------------------------------------------------
def a_ars(monto: float, moneda: str | None, api: ApiSettings) -> float | None:
    if moneda == "ARS":
        return monto
    if moneda == "USD":
        return monto * api.tipo_cambio_ars_por_usd
    return None


def monto_involucrado(state: dict, api: ApiSettings) -> tuple[float | None, str]:
    """En ARS: el ahorro de la acción propuesta o, si no hay acción, el mayor costo
    adicional por ajuste que informa el análisis."""
    accion = state.get("accion_propuesta")
    if accion and accion.get("ahorro_estimado") is not None:
        monto = a_ars(accion["ahorro_estimado"], accion.get("moneda"), api)
        return monto, f"ahorro estimado de la acción: {accion['ahorro_estimado']:,.2f} {accion.get('moneda')}"
    candidatos = [(a_ars(r.valor, r.unidad, api), r) for r in _resultados(state, "costo_adicional_12m")]
    candidatos = [(m, r) for m, r in candidatos if m is not None]
    if not candidatos:
        return None, "sin montos en el análisis"
    monto, r = max(candidatos, key=lambda c: c[0])
    return monto, f"costo adicional por ajuste de {r.contrato_id}: {r.valor:,.2f} {r.unidad}"


# ---------------------------------------------------------------------------
# Reglas de criticidad
# ---------------------------------------------------------------------------
def fase_actual(state: dict) -> str:
    """Antes de que el supervisor finalice: presupuesto. Después: final."""
    return FASE_FINAL if state.get("task_completed") else FASE_PRESUPUESTO


def ultima_aprobacion(state: dict, fase: str | None = None) -> dict[str, Any] | None:
    return next((a for a in reversed(state.get("aprobaciones") or []) if fase is None or a.get("fase") == fase), None)


@trazado("hitl.is_critical", solo_con_padre=True)
def is_critical(state: dict, api: ApiSettings | None = None) -> tuple[bool, str]:
    """¿Esta tarea necesita aprobación humana AHORA? Devuelve (crítica, motivo).

    Determinista y sin LLM: la decisión de pausar no puede depender de que un
    modelo "se acuerde" de pedir permiso.
    """
    api = api or get_api_settings()
    fase = fase_actual(state)
    motivos: list[str] = []
    if ultima_aprobacion(state, fase) is None:  # cada fase se aprueba una sola vez
        if fase == FASE_PRESUPUESTO:
            costo = state.get("costo_estimado_usd")
            if costo is not None and costo > api.hitl_cost_threshold_usd:
                motivos.append(f"regla 2: costo estimado USD {costo:.4f} > umbral USD {api.hitl_cost_threshold_usd}")
        else:
            accion = state.get("accion_propuesta")
            if accion:
                motivos.append(f"regla 1: acción con efectos secundarios ({accion['tipo']} para {accion['contrato_id']})")
            monto, detalle = monto_involucrado(state, api)
            if monto is not None and monto > api.hitl_amount_threshold_ars:
                motivos.append(f"regla 3: monto involucrado ARS {monto:,.0f} > umbral ARS "
                               f"{api.hitl_amount_threshold_ars:,.0f} ({detalle})")
    span = trace.get_current_span()
    span.set_attribute("hitl.fase", fase)
    span.set_attribute("hitl.critica", bool(motivos))
    if motivos:
        span.set_attribute("hitl.motivo", "; ".join(motivos))
    return bool(motivos), "; ".join(motivos)


# ---------------------------------------------------------------------------
# Herramienta con efectos secundarios
# ---------------------------------------------------------------------------
class RenegociacionInput(BaseModel):
    contrato_id: str = Field(description="ID del contrato, ej. CN-2026-003.")
    motivo: str = Field(description="Por qué se pide renegociar (con el dato que lo justifica).")
    ahorro_estimado: float | None = Field(default=None, description="Costo adicional que se busca evitar en 12 meses.")
    moneda: str | None = Field(default=None, description="'ARS' o 'USD'.")
    clave_idempotencia: str | None = Field(default=None, description="Evita registrar dos veces la misma solicitud.")


def crear_herramienta_renegociacion(redis: Any, outbox_key: str) -> StructuredTool:
    """`registrar_solicitud_renegociacion`: SIMULA el envío de una solicitud formal
    al proveedor escribiéndola en un "outbox" de Redis (patrón outbox: otro proceso
    la enviaría por mail o API). Ningún agente la tiene entre sus herramientas:
    solo la llama el nodo ejecutar_accion, después de la aprobación."""

    async def registrar(contrato_id: str, motivo: str, ahorro_estimado: float | None = None,
                        moneda: str | None = None, clave_idempotencia: str | None = None) -> dict[str, Any]:
        if contrato_id not in indice_contratos():
            return fallo(f"No existe el contrato {contrato_id}.")
        solicitud = {
            "solicitud_id": uuid.uuid4().hex[:12],
            "contrato_id": contrato_id,
            "proveedor": indice_contratos()[contrato_id]["proveedor"],
            "motivo": motivo,
            "ahorro_estimado": ahorro_estimado,
            "moneda": moneda,
            "registrada_at": ahora_utc().isoformat(),
        }
        if clave_idempotencia:
            # Si el worker se cae DESPUÉS de escribir pero ANTES de guardar el checkpoint,
            # el nodo se re-ejecuta: SET NX evita una segunda solicitud al proveedor.
            nueva = await redis.set(f"{outbox_key}:clave:{clave_idempotencia}", json.dumps(solicitud), nx=True)
            if not nueva:
                previa = json.loads(await redis.get(f"{outbox_key}:clave:{clave_idempotencia}"))
                return ok({**previa, "duplicada": True})
        await redis.lpush(outbox_key, json.dumps(solicitud, ensure_ascii=False))
        return ok(solicitud)

    return StructuredTool.from_function(
        coroutine=registrar,
        name="registrar_solicitud_renegociacion",
        description="Registra (en el outbox) una solicitud FORMAL de renegociación al proveedor. "
                    "Tiene efectos secundarios: SOLO se ejecuta después de una aprobación humana.",
        args_schema=RenegociacionInput,
    )


# ---------------------------------------------------------------------------
# Nodos del grafo
# ---------------------------------------------------------------------------
def crear_nodo_estimar_costo(settings: Settings):
    async def estimar_costo(state: dict) -> dict:
        estimacion = estimar_costo_previo(state.get("task") or "", settings)
        return {
            "costo_estimado_usd": estimacion["costo_usd"],
            "estimacion_costo": estimacion,
            "contributions": [Contribution(
                agent="control_costo", step=0,
                summary=f"Costo estimado antes de ejecutar: USD {estimacion['costo_usd']} "
                        f"(perfil {estimacion['perfil']}, alcance x{estimacion['factor_alcance']})",
                data=estimacion,
            )],
        }
    return estimar_costo


def crear_nodo_proponer_accion():
    async def proponer(state: dict) -> dict:
        accion, explicacion = proponer_accion(state)
        return {
            "accion_propuesta": accion,
            "contributions": [Contribution(agent="hitl", step=state.get("step_count", 0),
                                           summary=f"Acción: {explicacion}", data={"accion_propuesta": accion})],
        }
    return proponer


def payload_aprobacion(state: dict, motivo: str, api: ApiSettings) -> dict[str, Any]:
    """Lo que ve el humano: qué se propone, por qué es crítico, cuánto cuesta y un resumen."""
    fase = fase_actual(state)
    monto, detalle_monto = monto_involucrado(state, api)
    respuesta = state.get("final_answer") or ""
    return {
        "fase": fase,
        "motivo": motivo,
        "accion_propuesta": state.get("accion_propuesta"),
        "costo_estimado_usd": state.get("costo_estimado_usd"),
        "monto_involucrado_ars": None if monto is None else round(monto, 2),
        "detalle_monto": detalle_monto,
        "resumen": (respuesta[:1200] + ("..." if len(respuesta) > 1200 else "")) if respuesta
        else f"Todavía no se ejecutó ningún agente. Consulta: {state.get('task')}",
        "datos": {
            "estimacion_costo": state.get("estimacion_costo"),
            "contratos_calculados": sorted({r.contrato_id for r in state.get("analysis_results") or [] if r.contrato_id}),
        },
        "como_responder": "POST /tasks/{job_id}/approve con {approved, comment, approver} y el header X-Approval-Key",
    }


def crear_nodo_aprobacion(api: ApiSettings):
    async def aprobacion_humana(state: dict) -> dict:
        critica, motivo = is_critical(state, api)
        if not critica:
            return {}
        # interrupt() detiene el grafo ACÁ y guarda el checkpoint. Al reanudar con
        # Command(resume=decision), el nodo se re-ejecuta desde el principio y esta
        # misma llamada devuelve `decision` (por eso todo lo de arriba es determinista).
        decision = interrupt(payload_aprobacion(state, motivo, api))
        registro = {
            "fase": fase_actual(state),
            "approved": bool(decision.get("approved")),
            "approver": decision.get("approver") or "desconocido",
            "comment": decision.get("comment") or "",
            "decided_at": decision.get("decided_at") or ahora_utc().isoformat(),
            "motivo": motivo,
        }
        veredicto = "APROBADA" if registro["approved"] else "RECHAZADA"
        return {
            "aprobaciones": [registro],
            "rechazada": not registro["approved"],
            "contributions": [Contribution(
                agent="hitl", step=state.get("step_count", 0),
                summary=f"Aprobación humana ({registro['fase']}) {veredicto} por {registro['approver']}: "
                        f"{registro['comment'] or 'sin comentario'}",
                data=registro,
            )],
            "messages": [AIMessage(content=f"[hitl] {veredicto}", name="hitl")],
        }
    return aprobacion_humana


def crear_nodo_ejecutar_accion(herramienta: StructuredTool):
    @trazado("hitl.ejecutar_accion")
    async def ejecutar_accion(state: dict, config: RunnableConfig) -> dict:
        accion = state.get("accion_propuesta")
        aprobacion = ultima_aprobacion(state, FASE_FINAL)
        # Defensa en profundidad: aunque el ruteo ya lo garantiza, sin aprobación no se ejecuta.
        if not accion or not aprobacion or not aprobacion["approved"]:
            raise RuntimeError("ejecutar_accion sin una aprobación humana vigente")
        thread_id = ((config or {}).get("configurable") or {}).get("thread_id")
        resultado = await herramienta.ainvoke({
            "contrato_id": accion["contrato_id"], "motivo": accion["motivo"],
            "ahorro_estimado": accion.get("ahorro_estimado"), "moneda": accion.get("moneda"),
            "clave_idempotencia": f"{thread_id}:{accion['contrato_id']}" if thread_id else None,
        })
        trace.get_current_span().set_attribute("hitl.accion_ok", bool(resultado.get("ok")))
        if not resultado.get("ok"):
            raise RuntimeError(f"La acción falló: {resultado.get('error')}")
        return {
            "accion_ejecutada": resultado["data"],
            "contributions": [Contribution(
                agent="hitl", step=state.get("step_count", 0),
                summary=f"Solicitud de renegociación registrada en el outbox ({resultado['data']['solicitud_id']})",
                data=resultado["data"],
            )],
        }
    return ejecutar_accion


# ---------------------------------------------------------------------------
# Lógica de POST /tasks/{id}/approve
# ---------------------------------------------------------------------------
@trazado("hitl.aplicar_decision", solo_con_padre=True)
async def aplicar_decision(store: Any, job_id: str, pedido: ApprovalRequest) -> JobRecord:
    """Registra la decisión y reencola el job para que un worker lo reanude.

    La transición AWAITING_APPROVAL -> RUNNING es atómica (ver JobStore): si llegan
    dos aprobaciones a la vez, solo una gana; la otra recibe 409.
    """
    from app.job_store import JobNoEncontrado, TransicionInvalida

    job = await store.obtener(job_id)
    if job is None:
        raise JobNoEncontrado(job_id)
    if job.status != JobStatus.AWAITING_APPROVAL:
        raise TransicionInvalida(job_id, job.status, JobStatus.RUNNING)
    pendiente = job.pending_approval or {}
    aprobacion = Approval(approved=pedido.approved, approver=pedido.approver, comment=pedido.comment,
                          fase=pendiente.get("fase"), interrupt_id=pendiente.get("interrupt_id"))
    actualizado = await store.transicionar(job_id, JobStatus.RUNNING, desde={JobStatus.AWAITING_APPROVAL},
                                           approval=aprobacion, pending_approval=None)
    await store.encolar(job_id)
    logger.info("Job %s %s por %s", job_id, "aprobado" if pedido.approved else "rechazado", pedido.approver)
    return actualizado
