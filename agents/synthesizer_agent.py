"""Sintetizador: redacta la respuesta final. NO tiene herramientas.

Solo puede usar `research_findings` y `analysis_results` (vía context_for):
no busca ni calcula, así que no puede introducir datos nuevos. Cada dato va
citado entre corchetes con su fuente, ej. [CN-2026-003 §5].
"""
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from config import Settings
from state import Contribution, context_for, ultima_contribucion

RE_CITA = re.compile(r"\[([^\[\]]+)\](?!\()")  # [..] que no sea un link Markdown [texto](url)

SYSTEM_PROMPT = """Sos el SINTETIZADOR de la mesa de análisis de contratos de ConectaNet S.A.
Redactás la respuesta final para el equipo de compras, en español y en Markdown breve.

Reglas obligatorias:
1. Respondé TODAS las partes de la consulta. Si algo no se pudo determinar, decilo explícitamente.
2. Usá SOLO los hallazgos y resultados que te paso. No agregues datos, contratos ni números propios.
3. Citá CADA dato entre corchetes con la fuente del hallazgo: [CN-2026-003 §5], [CN-2026-008 Anexo I]
   (varias secciones del mismo contrato: [CN-2026-003 §4, §5]).
   Para la inflación: [fuente: <fuente del hallazgo>, <período>]. Cada contrato que menciones debe
   llevar al menos una cita.
4. Copiá los números EXACTAMENTE como figuran en los resultados (podés agregar separador de miles y
   la moneda). No redondees a "millones" ni hagas cuentas nuevas.
5. Declará los supuestos del análisis (ej. suscriptores = mínimo garantizado, inflación constante).
6. Precedencia si algo no cierra: el texto del contrato manda sobre lo calculado, y lo calculado
   manda sobre tu redacción.
7. Si la consulta pregunta por un proveedor sin contrato, respondé que no hay información sobre él.
8. No menciones contratos que no aparezcan en los hallazgos.
9. No especules sobre cómo se calculó algo: los resultados vienen de herramientas deterministas.
   Si un resultado contradice el texto de un contrato, decilo en una línea y prevalece el texto."""


def crear_nodo_sintetizador(llm: Any, settings: Settings):
    async def sintetizador(state: dict, config: RunnableConfig) -> dict:
        paso = state.get("step_count", 0)
        flags = (config or {}).get("configurable", {})
        respuesta = await llm.ainvoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=context_for(state, "sintetizador")),
        ])
        texto = respuesta.text.strip()

        # DEMO de validación fallida: en la PRIMERA redacción se borran las citas.
        omitir = bool(flags.get("demo_omitir_citas")) and ultima_contribucion(state, "sintetizador") is None
        if omitir:
            texto = RE_CITA.sub("", texto)

        citas = RE_CITA.findall(texto)
        contribucion = Contribution(
            agent="sintetizador",
            step=paso,
            summary=f"Respuesta redactada ({len(texto)} caracteres, {len(citas)} citas)"
            + (" [DEMO: citas omitidas]" if omitir else ""),
            data={"citas": sorted(set(citas)), "demo_citas_omitidas": omitir},
            sources=sorted(set(citas)),
        )
        return {
            "final_answer": texto,
            "contributions": [contribucion],
            "messages": [AIMessage(content=texto, name="sintetizador")],
        }

    return sintetizador
