"""Nodo de Validación: control de calidad ANTES de terminar.

Dos capas:
1. Reglas deterministas (gratis, rápidas y sin opinión):
   - números: cada número de la respuesta es trazable a analysis_results o a un hallazgo;
   - contratos: cada contrato mencionado tiene un hallazgo con cita Y está citado en la respuesta;
   - contradicciones: hallazgos entre sí, o hallazgos vs. análisis (con/sin ajuste);
   - formato de citas: [CN-2026-003 §5], [CN-2026-008 Anexo I] o [fuente: ...].
2. Juez LLM (Haiku), solo si pasan las reglas: rúbrica de 1 a 5 en completitud,
   grounding, coherencia y claridad. No se gasta un LLM en algo ya rechazado.
   Umbrales por criterio (umbrales_juez): grounding exige MIN_GROUNDING_SCORE (4),
   el resto MIN_JUDGE_SCORE (3).

Devuelve un ValidationReport con el agente a refinar y feedback accionable.
El supervisor decide con ese reporte.
"""
import hashlib
import json
import logging
import re
from collections import defaultdict
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from config import Settings
from llm import salida_estructurada
from state import AnalysisResult, Contribution, ResearchFinding, ValidationReport
from tools.search_tools import indice_contratos

logger = logging.getLogger(__name__)

RE_CITA = re.compile(r"\[([^\[\]]+)\](?!\()")
# Una o varias secciones del mismo contrato: [CN-2026-001 §4], [CN-2026-001 §4, §5], [CN-2026-008 §5 y Anexo I]
RE_CITA_CONTRATO = re.compile(r"^(CN-\d{4}-\d{3}) (§\d+|Anexo [IVX]+)(\s*(,|y)\s*(§\d+|Anexo [IVX]+))*$")
RE_CITA_EXTERNA = re.compile(r"^fuente: .+", re.I)
RE_ID = re.compile(r"CN-\d{4}-\d{3}")
RE_NUMERO = re.compile(r"(?<![\w.,])-?\d+(?:[.,]\d+)*")

# Si hay varios problemas, se refina primero lo que está "más arriba" en la
# cadena: sin buenos datos no hay buen cálculo, y sin buen cálculo no hay buena respuesta.
PRIORIDAD = {"investigador": 0, "analista": 1, "sintetizador": 2}


def answer_id(texto: str | None) -> str:
    return hashlib.sha1((texto or "").encode("utf-8")).hexdigest()[:10]


# ---------------------------------------------------------------------------
# Números
# ---------------------------------------------------------------------------
def interpretaciones(token: str) -> set[float]:
    """Valores posibles de un número escrito en formato argentino o inglés.

    '1.234.567,89' y '1,234,567.89' -> 1234567.89; '2,3' -> 2.3;
    '1.200' es ambiguo (1200 o 1.2): se devuelven ambas lecturas.
    """
    t = token.strip(".,")
    signo = -1 if t.startswith("-") else 1
    t = t.lstrip("-")
    if "." in t and "," in t:
        decimal = "." if t.rfind(".") > t.rfind(",") else ","
        miles = "," if decimal == "." else "."
        return {signo * float(t.replace(miles, "").replace(decimal, "."))}
    for sep in (".", ","):
        if sep in t:
            lecturas = set()
            if re.fullmatch(rf"\d{{1,3}}(\{sep}\d{{3}})+", t):
                lecturas.add(signo * float(t.replace(sep, "")))  # separador de miles
            if t.count(sep) == 1:
                lecturas.add(signo * float(t.replace(sep, ".")))  # separador decimal
            return lecturas
    return {signo * float(t)}


def numeros_en_texto(texto: str) -> list[tuple[str, set[float]]]:
    return [(m.group(0), interpretaciones(m.group(0))) for m in RE_NUMERO.finditer(texto)]


def _ignorable(valores: set[float]) -> bool:
    """Enteros chicos (ordinales, conteos, 'cada 6 meses') y años no se exigen trazables."""
    return all(v.is_integer() and (0 <= v <= 12 or 1900 <= v <= 2100) for v in valores)


def numeros_permitidos(findings: list[ResearchFinding], results: list[AnalysisResult]) -> list[float]:
    textos: list[str] = []
    numeros: list[float] = []
    for r in results:
        numeros.append(r.valor)
        textos += [r.formula, *r.supuestos, *r.inputs]
    for f in findings:
        textos += [f.afirmacion, f.cita_textual]
        numeros += [v for v in f.datos.model_dump().values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    for t in textos:
        for _, vals in numeros_en_texto(t):
            numeros += list(vals)
    return numeros


def _coincide(valores: set[float], permitidos: list[float]) -> bool:
    return any(abs(v - p) <= max(0.051, abs(p) * 0.005) for v in valores for p in permitidos)


# ---------------------------------------------------------------------------
# Reglas deterministas
# ---------------------------------------------------------------------------
def reglas_deterministas(
    respuesta: str, findings: list[ResearchFinding], results: list[AnalysisResult]
) -> list[tuple[str, str]]:
    """Devuelve una lista de (agente_responsable, problema)."""
    problemas: list[tuple[str, str]] = []
    if not respuesta.strip():
        return [("sintetizador", "La respuesta final está vacía.")]

    citas = RE_CITA.findall(respuesta)

    # 1) Formato de citas
    citados: set[str] = set()
    for cita in citas:
        for parte in (p.strip() for p in cita.split(";")):
            m = RE_CITA_CONTRATO.match(parte)
            if m:
                citados.add(m.group(1))
            elif not RE_CITA_EXTERNA.match(parte):
                problemas.append(("sintetizador", f"Cita con formato inválido: [{parte}]. Usá [CN-2026-NNN §N], [CN-2026-NNN §4, §5], [CN-2026-NNN Anexo I] o [fuente: ...]."))

    # 2) Contratos mencionados: con hallazgo citado y con cita en la respuesta
    indice = indice_contratos()
    mencionados = set(RE_ID.findall(respuesta))
    for cid, d in indice.items():
        if re.search(rf"(?<!\w){re.escape(d['proveedor'])}(?!\w)", respuesta, flags=re.I):
            mencionados.add(cid)
    con_hallazgo = {f.contrato_id for f in findings if f.contrato_id and f.cita_textual.strip()}
    for cid in sorted(mencionados):
        nombre = indice.get(cid, {}).get("proveedor", cid)
        if cid not in con_hallazgo:
            problemas.append(("investigador", f"{cid} ({nombre}) aparece en la respuesta pero no tiene un hallazgo con cita textual."))
        if cid not in citados:
            problemas.append(("sintetizador", f"{cid} ({nombre}) se menciona sin cita. Agregá [{cid} §N]."))

    # 3) Contradicciones (el texto del contrato manda sobre lo calculado)
    ajuste_por_contrato: dict[str, set[bool]] = defaultdict(set)
    for f in findings:
        if f.contrato_id and f.datos.tiene_ajuste is not None:
            ajuste_por_contrato[f.contrato_id].add(f.datos.tiene_ajuste)
    for cid, valores in ajuste_por_contrato.items():
        if len(valores) > 1:
            problemas.append(("investigador", f"{cid}: hay hallazgos 'con ajuste' y 'sin ajuste'. Verificar con obtener_contrato."))
    for r in results:
        if r.contrato_id and r.aplica_ajuste and ajuste_por_contrato.get(r.contrato_id) == {False}:
            problemas.append(("analista", f"{r.contrato_id}: '{r.metrica}' se calculó CON ajuste, pero el contrato dice que NO ajusta. Recalcular sin ajuste."))

    # 4) Números trazables (sin contar citas, IDs ni fechas)
    limpio = RE_CITA.sub(" ", respuesta)
    limpio = RE_ID.sub(" ", limpio)
    limpio = re.sub(r"\d{4}-\d{2}(-\d{2})?", " ", limpio)
    limpio = re.sub(r"^\s*\d+[.)]\s", " ", limpio, flags=re.M)  # marcadores de listas numeradas
    permitidos = numeros_permitidos(findings, results)
    sueltos = sorted({tok for tok, vals in numeros_en_texto(limpio) if not _ignorable(vals) and not _coincide(vals, permitidos)})
    if sueltos:
        problemas.append(("sintetizador", f"Números sin respaldo en analysis_results ni en los hallazgos: {', '.join(sueltos[:8])}. Usá solo valores calculados."))
    return problemas


# ---------------------------------------------------------------------------
# Juez LLM
# ---------------------------------------------------------------------------
class JuicioLLM(BaseModel):
    completitud: int = Field(description="1 a 5: ¿responde TODAS las partes de la consulta?")
    grounding: int = Field(description="1 a 5: ¿cada dato se apoya en los hallazgos/resultados?")
    coherencia: int = Field(description="1 a 5: ¿sin contradicciones internas ni con los datos?")
    claridad: int = Field(description="1 a 5: ¿clara, breve y accionable?")
    issues: list[str]
    agent_to_refine: Literal["investigador", "analista", "sintetizador", "ninguno"]
    feedback: str = Field(description="Qué corregir, concreto y accionable. Vacío si está bien.")


CRITERIOS = ("completitud", "grounding", "coherencia", "claridad")


def umbrales_juez(settings: Settings) -> dict[str, int]:
    """Nota mínima por criterio. Grounding es el más exigente (nunca menor que el general)."""
    umbrales = dict.fromkeys(CRITERIOS, settings.min_judge_score)
    umbrales["grounding"] = max(settings.min_judge_score, settings.min_grounding_score)
    return umbrales


def criterios_bajo_umbral(scores: dict[str, int], umbrales: dict[str, int]) -> list[str]:
    """Ej.: ["grounding 3 < 4"]. Vacío si todos los criterios alcanzan su umbral."""
    return [f"{c} {scores[c]} < {umbrales[c]}" for c in CRITERIOS if c in scores and scores[c] < umbrales[c]]


PROMPT_JUEZ = """Sos un revisor estricto. Evaluá la RESPUESTA a la CONSULTA usando SOLO los HALLAZGOS y
RESULTADOS como verdad. Puntuá de 1 a 5 cada criterio (5 = excelente, 3 = aceptable, 1 = inaceptable):
completitud, grounding, coherencia y claridad.
Escala de GROUNDING (es el criterio que más pesa). Juzgá los HECHOS: números, fechas, períodos,
índices, topes, frecuencias, cláusulas y fuentes.
- 5: cada hecho aparece en un hallazgo o resultado.
- 4: todos los hechos están respaldados; solo hay diferencias de forma (redondeo, formato, sinónimos).
- 3: al menos un hecho NO está en los datos o los tergiversa (ej. otro período que el de la fuente,
  un dato de un índice usado para otro, el mes de un ajuste que no figura en el resultado).
- 1-2: hay datos inventados o que contradicen los hallazgos o resultados.
Los RESULTADOS los calculó una herramienta con todos los decimales: son la VERDAD. No rehagas cuentas
ni propongas otros valores; verificá que la respuesta los copie fielmente (salvo redondeo de forma).
NO bajes grounding por razonamientos que se deducen directamente de los datos (ej. "sin tope, el
ajuste no tiene límite"; "monedas distintas, se compara en %") ni por la estructura o el tono.
Si grounding < 5, en issues copiá el hecho exacto sin respaldo y decí qué dato lo contradice o falta.
- Si un dato no existe en los hallazgos (ej. un proveedor sin contrato), una respuesta que lo dice
  claramente es COMPLETA.
- agent_to_refine: "investigador" si faltan datos de contratos, "analista" si faltan o están mal los
  cálculos, "sintetizador" si el problema es la redacción o las citas, "ninguno" si está bien."""


async def juzgar(llm: Any, settings: Settings, state: dict) -> JuicioLLM | None:
    datos = {
        "hallazgos": [f.model_dump(exclude_none=True) for f in state.get("research_findings") or []],
        "resultados": [r.model_dump(exclude_none=True) for r in state.get("analysis_results") or []],
    }
    try:
        juicio: JuicioLLM = await salida_estructurada(llm, JuicioLLM, settings).ainvoke([
            SystemMessage(content=PROMPT_JUEZ),
            HumanMessage(content=f"CONSULTA:\n{state['task']}\n\nRESPUESTA:\n{state['final_answer']}\n\n"
                                 f"DATOS:\n{json.dumps(datos, ensure_ascii=False)}"),
        ])
    except Exception as exc:  # noqa: BLE001 - el juez es una capa extra: si falla, deciden las reglas
        logger.warning("El juez LLM falló (%s); se valida solo con reglas.", type(exc).__name__)
        return None
    for campo in CRITERIOS:
        setattr(juicio, campo, min(5, max(1, getattr(juicio, campo))))
    return juicio


def crear_nodo_validador(llm: Any, settings: Settings):
    async def validador(state: dict) -> dict:
        paso = state.get("step_count", 0)
        respuesta = state.get("final_answer") or ""
        problemas = reglas_deterministas(respuesta, state.get("research_findings") or [], state.get("analysis_results") or [])

        juicio = None if problemas else await juzgar(llm, settings, state)
        scores: dict[str, int] = {}
        umbrales = umbrales_juez(settings)
        bajos: list[str] = []
        issues = [p for _, p in problemas]
        if juicio:
            scores = {k: getattr(juicio, k) for k in CRITERIOS}
            bajos = criterios_bajo_umbral(scores, umbrales)
            if bajos:
                issues += [f"Juez por debajo del umbral: {', '.join(bajos)}."] + juicio.issues
        passed = not issues

        agente = None
        feedback = ""
        if not passed:
            if problemas:
                agente = min((a for a, _ in problemas), key=PRIORIDAD.__getitem__)
                feedback = "Corregí: " + " ".join(p for a, p in problemas if a == agente)
            else:
                agente = juicio.agent_to_refine if juicio.agent_to_refine != "ninguno" else "sintetizador"
                feedback = f"[{', '.join(bajos)}] " + (juicio.feedback or "; ".join(juicio.issues))

        reporte = ValidationReport(
            passed=passed, scores=scores, issues=issues, agent_to_refine=agente,
            feedback=feedback, answer_id=answer_id(respuesta),
        )
        resumen = "APROBADA" if passed else f"RECHAZADA ({len(issues)} problema(s)) -> refinar: {agente}"
        if scores:
            resumen += f" | juez: {scores}"
        if bajos:
            resumen += f" | bajo umbral: {', '.join(bajos)}"
        contribucion = Contribution(
            agent="validador", step=paso, summary=resumen,
            data={
                "reglas_deterministas": [p for _, p in problemas],
                "juez": juicio.model_dump() if juicio else None,
                "umbrales": umbrales,
            },
        )
        return {
            "validation": reporte,
            "contributions": [contribucion],
            "messages": [AIMessage(content=resumen, name="validador")],
        }

    return validador
