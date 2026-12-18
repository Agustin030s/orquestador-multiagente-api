"""Investigador: agente ReAct con herramientas de BÚSQUEDA (y solo esas).

Encuentra cláusulas y datos externos y los devuelve como `ResearchFinding`,
cada uno con su cita textual. Después de la extracción, el código verifica
cada cita contra los resultados reales de las herramientas: una cita que no
aparece literalmente se descarta (el LLM no puede "inventar" una cláusula).
"""
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from agents.base import (
    crear_agente_react, ejecutar_react, extraer, normalizar, observaciones_como_texto, textos_de, cita_verificada,
)
from config import Settings
from state import Contribution, DatosClausula, ResearchFinding, context_for, ultima_contribucion
from tools.search_tools import (
    HERRAMIENTAS_INVESTIGADOR, buscar_indice_inflacion, crear_buscar_clausulas_sin_anexos,
    indice_contratos, proveedores_validos,
)

logger = logging.getLogger(__name__)

RE_FUENTE = re.compile(r"^(CN-\d{4}-\d{3}) (§\d+|Anexo [IVX]+)$")


def system_prompt(max_pasos: int) -> str:
    return f"""Sos el INVESTIGADOR de la mesa de análisis de contratos de ConectaNet S.A.
Tu trabajo es ENCONTRAR información; no calculás ni recomendás nada.

Contratos existentes (no hay otros): {", ".join(f"{cid} = {d['proveedor']}" for cid, d in indice_contratos().items())}.

Cómo trabajar:
1. buscar_clausulas para ubicar cláusulas (k hasta 10; filtrá por proveedor si la consulta nombra uno).
2. obtener_contrato para VERIFICAR: si una cláusula remite a un anexo u otra cláusula, si el
   supervisor pide verificar, o si un texto parece contradictorio (ej. menciona la inflación
   para NEGAR el ajuste).
3. buscar_indice_inflacion si hay que calcular ajustes: 'IPC' para contratos en ARS, 'CPI' para USD.
4. Para un costo hacen falta precio, moneda y mínimo garantizado (cláusula 4) además del ajuste.
5. Si la consulta nombra un proveedor que no está en la lista, llamá UNA vez a buscar_clausulas con ese
   proveedor (deja constancia del rechazo) y no busques más: informá que no hay contrato con él.
6. Hacé varias llamadas EN PARALELO cuando puedas. Tenés como máximo {max_pasos} rondas.
Al terminar, resumí en 2 o 3 líneas qué encontraste y qué no."""


EXTRACCION = """Extraé hallazgos (findings) SOLO a partir de los resultados de herramientas de abajo.
Reglas:
- Un hallazgo por contrato y por cláusula relevante para la consulta (ej. uno para §4 precio y
  otro para §5 o Anexo I ajuste).
- cita_textual: COPIÁ LITERALMENTE una o dos oraciones del campo "texto" de la herramienta. Sin parafrasear.
- fuente: exactamente el "ref" del fragmento (ej. "CN-2026-003 §5" o "CN-2026-008 Anexo I").
- datos: completá SOLO los valores que estén en la cita (precio_por_suscriptor, moneda,
  minimo_suscriptores, tiene_ajuste, indice, frecuencia_meses, tope_pct). Si el texto NIEGA el
  ajuste, tiene_ajuste=false. Si remite a un anexo que no leíste, tiene_ajuste=true y dejá vacíos
  indice y frecuencia.
- confianza: 1.0 si la cita es explícita; menos si es ambigua.
- NO incluyas los datos de inflación (se agregan solos) ni contratos que no estén en los resultados.
- Si no hay nada relevante, devolvé findings vacío y sin_resultados=true."""


class SalidaInvestigador(BaseModel):
    # resumen y sin_resultados van primero y con default: si el modelo los omite,
    # los findings igual se aprovechan.
    resumen: str = Field(default="", description="Qué se encontró y qué no, en 1 o 2 oraciones.")
    sin_resultados: bool = False
    findings: list[ResearchFinding] = Field(default_factory=list)


def findings_de_inflacion(observaciones: list[dict[str, Any]]) -> list[ResearchFinding]:
    """El dato de inflación lo arma el CÓDIGO a partir de la herramienta (no el LLM)."""
    findings: dict[str, ResearchFinding] = {}
    for o in observaciones:
        salida = o["salida"]
        if o["nombre"] != "buscar_indice_inflacion" or not isinstance(salida, dict) or not salida.get("ok"):
            continue
        d = salida["data"]
        findings[d["indice"]] = ResearchFinding(
            contrato_id=None,
            proveedor=None,
            afirmacion=f"Inflación mensual {d['indice']}: {d['valor_mensual_pct']}% (período {d['periodo']}, modo {d['modo']}).",
            cita_textual=d.get("fragmento") or f"{d['indice']} {d['periodo']}: {d['valor_mensual_pct']}% mensual",
            fuente=d.get("url") or d["fuente"],
            confianza=0.9 if d["modo"] == "simulado" else 0.8,
            datos=DatosClausula(indice=d["indice"], inflacion_mensual_pct=d["valor_mensual_pct"], periodo=d["periodo"]),
        )
    return list(findings.values())


def verificar_findings(findings: list[ResearchFinding], observaciones: list[dict[str, Any]]) -> tuple[list[ResearchFinding], list[str]]:
    """Grounding: se conserva un hallazgo solo si su cita está en una observación real."""
    corpus = normalizar(" \n ".join(t for o in observaciones for t in textos_de(o["salida"])))
    indice = indice_contratos()
    aceptados, descartados = [], []
    for f in findings:
        m = RE_FUENTE.match(f.fuente.strip())
        if f.contrato_id not in indice:
            descartados.append(f"{f.contrato_id}: contrato inexistente")
        elif not m or m.group(1) != f.contrato_id:
            descartados.append(f"{f.contrato_id}: fuente con formato inválido ('{f.fuente}')")
        elif not cita_verificada(f.cita_textual, corpus):
            descartados.append(f"{f.fuente}: la cita no aparece literalmente en las herramientas")
        else:
            f.proveedor = indice[f.contrato_id]["proveedor"]  # el nombre oficial, no el del LLM
            aceptados.append(f)
    return aceptados, descartados


def crear_nodo_investigador(llm: Any, settings: Settings):
    async def investigador(state: dict, config: RunnableConfig) -> dict:
        paso = state.get("step_count", 0)
        flags = (config or {}).get("configurable", {})
        herramientas = HERRAMIENTAS_INVESTIGADOR
        demo_incompleta = bool(flags.get("demo_busqueda_incompleta")) and ultima_contribucion(state, "investigador") is None
        if demo_incompleta:
            # DEMO de refinamiento: la 1.ª pasada no ve anexos ni puede leer contratos completos.
            herramientas = [crear_buscar_clausulas_sin_anexos(), buscar_indice_inflacion]

        contexto = context_for(state, "investigador")
        agente = crear_agente_react(llm, herramientas, system_prompt(settings.max_agent_steps))
        ejecucion = await ejecutar_react(agente, contexto, settings.max_agent_steps)

        salida, error = await extraer(llm, SalidaInvestigador, [
            SystemMessage(content=EXTRACCION),
            HumanMessage(content=f"{contexto}\n\nRESULTADOS DE HERRAMIENTAS:\n{observaciones_como_texto(ejecucion)}"),
        ], settings)
        salida = salida or SalidaInvestigador(resumen=f"No se pudo estructurar el resultado ({error}).")
        aceptados, descartados = verificar_findings(salida.findings, ejecucion.observaciones)
        aceptados += findings_de_inflacion(ejecucion.observaciones)

        contratos = sorted({f.contrato_id for f in aceptados if f.contrato_id})
        resumen = f"{len(aceptados)} hallazgos verificados ({', '.join(contratos) or 'ningún contrato'})"
        if descartados:
            resumen += f"; {len(descartados)} descartados por no tener cita verificable"
        contribucion = Contribution(
            agent="investigador",
            step=paso,
            summary=f"{resumen}. {salida.resumen}",
            data={
                "herramientas": ejecucion.herramientas,
                "contratos": contratos,
                "descartados": descartados,
                "sin_resultados": not aceptados,
                "pasos_react": ejecucion.pasos,
                "limite_alcanzado": ejecucion.cortado,
                "demo_busqueda_incompleta": demo_incompleta,
                "error_extraccion": error,
                "proveedores_validos": proveedores_validos() if salida.sin_resultados else None,
            },
            sources=sorted({f.fuente for f in aceptados}),
        )
        return {
            "research_findings": aceptados,
            "contributions": [contribucion],
            "messages": [AIMessage(content=contribucion.summary, name="investigador")],
        }

    return investigador
