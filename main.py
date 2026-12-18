"""CLI del orquestador: muestra la delegación EN VIVO y guarda la traza en docs/.

Uso:
    python main.py "¿Qué contratos tienen ajuste por inflación y cuánto costarían en 12 meses?"
    python main.py "..." --trace     # además envía trazas a Arize Phoenix (si está corriendo)
    python main.py "..." -v          # logs detallados

Se usa astream(stream_mode="updates"): cada evento trae lo que devolvió UN
nodo, así se ve cada decisión del supervisor y cada aporte apenas ocurre.
"""
import argparse
import asyncio
import json
import logging
import sys
import time
import uuid
from datetime import datetime
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.errors import GraphRecursionError

from config import DOCS_DIR, TRAZAS_DIR, Settings, get_settings
from llm import LLMs, describir_error
from state import estado_inicial
from agents.validator_agent import answer_id

logger = logging.getLogger("orquestador")


# ---------------------------------------------------------------------------
# Presentación de cada evento
# ---------------------------------------------------------------------------
def _herramientas(contribucion) -> str:
    usadas = contribucion.data.get("herramientas") or []
    if not usadas:
        return "      herramientas: (ninguna)"
    lineas = []
    for h in usadas:
        args = json.dumps(h["args"], ensure_ascii=False)
        lineas.append(f"      - {h['nombre']}({args[:110]}{'...' if len(args) > 110 else ''}) -> {'ok' if h['ok'] else 'ERROR'}")
    return "\n".join(lineas)


def describir_evento(nodo: str, update: dict[str, Any]) -> str:
    aportes = update.get("contributions") or []
    if nodo == "supervisor":
        lineas = []
        for c in aportes:
            if c.data.get("conflicto"):
                lineas.append(f"   [CONFLICTO] {c.summary}")
                continue
            lineas.append(f"\n[SUPERVISOR | paso {c.step}] -> {c.data['next_agent'].upper()}")
            lineas.append(f"   por qué: {c.summary.split(': ', 1)[-1]}")
            if c.data.get("instruccion"):
                lineas.append(f"   instrucción: {c.data['instruccion']}")
            for nota in c.data.get("guardrails") or []:
                lineas.append(f"   guardrail: {nota}")
        if update.get("revision_counts"):
            lineas.append(f"   (revisión: {update['revision_counts']})")
        return "\n".join(lineas)
    lineas = []
    for c in aportes:
        lineas.append(f"[{nodo.upper()}] {c.summary}")
        if nodo in ("investigador", "analista"):
            lineas.append(_herramientas(c))
            for d in c.data.get("descartados") or []:
                lineas.append(f"      descartado: {d}")
            for f in c.data.get("datos_faltantes") or []:
                lineas.append(f"      DATO FALTANTE: {f}")
        if nodo == "validador":
            for p in (update["validation"].issues if update.get("validation") else []):
                lineas.append(f"      problema: {p}")
    return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Ejecución
# ---------------------------------------------------------------------------
def _serializable(valor: Any) -> Any:
    if hasattr(valor, "model_dump"):
        return valor.model_dump()
    if isinstance(valor, dict):
        return {k: _serializable(v) for k, v in valor.items()}
    if isinstance(valor, list):
        return [_serializable(v) for v in valor]
    return valor


async def ejecutar_consulta(
    consulta: str,
    *,
    app: Any = None,
    settings: Settings | None = None,
    demo: dict[str, bool] | None = None,
    verbose: bool = True,
    guardar_traza: bool = True,
    nombre_traza: str | None = None,
) -> dict[str, Any]:
    """Ejecuta una consulta y devuelve un resumen + la traza de delegación.

    `demo` activa los flags de demostración (ver demo.ipynb):
    - demo_busqueda_incompleta: la 1.ª búsqueda no ve anexos (fuerza un refinamiento).
    - demo_omitir_citas: la 1.ª redacción sale sin citas (fuerza una validación fallida).
    """
    from graph import build_graph, crear_checkpointer

    settings = settings or get_settings()
    app = app or build_graph(checkpointer=crear_checkpointer(), llms=LLMs.por_defecto(settings), settings=settings)
    thread_id = f"consulta-{uuid.uuid4().hex[:8]}"
    uso = UsageMetadataCallbackHandler()
    config = {
        "configurable": {"thread_id": thread_id, **(demo or {})},
        "recursion_limit": settings.recursion_limit,  # red de seguridad final
        "callbacks": [uso],
    }
    imprimir = print if verbose else (lambda *a, **k: None)
    imprimir(f"CONSULTA: {consulta}\n" + "=" * 100)

    eventos: list[dict[str, Any]] = []
    error = None
    inicio = time.perf_counter()
    try:
        async for chunk in app.astream(estado_inicial(consulta), config, stream_mode="updates"):
            for nodo, update in chunk.items():
                if not update:
                    continue
                imprimir(describir_evento(nodo, update))
                eventos.append({
                    "nodo": nodo,
                    "segundos": round(time.perf_counter() - inicio, 1),
                    "aportes": _serializable(update.get("contributions") or []),
                    **({"validacion": _serializable(update["validation"])} if update.get("validation") else {}),
                })
    except GraphRecursionError:
        error = f"Se alcanzó el recursion_limit ({settings.recursion_limit}) del grafo."
        imprimir(f"\nERROR: {error}")

    final = (await app.aget_state(config)).values
    respuesta = final.get("final_answer") or "No se pudo generar una respuesta."
    v = final.get("validation")
    contribuciones = final.get("contributions") or []
    recorrido = [e["nodo"] for e in eventos]
    resumen = {
        "consulta": consulta,
        "thread_id": thread_id,
        "modelos": settings.modelos,
        "flags_demo": demo or {},
        "pasos_supervisor": final.get("step_count", 0),
        "recorrido": recorrido,
        "agentes": sorted(set(recorrido) - {"supervisor"}),
        "revisiones": final.get("revision_counts") or {},
        "aprobada": bool(v and v.passed and v.answer_id == answer_id(respuesta)),
        "scores": v.scores if v else {},
        "conflictos": [c.summary for c in contribuciones if c.data.get("conflicto")],
        "advertencias": [n for c in contribuciones for n in c.data.get("guardrails") or [] if "ADVERTENCIA" in n],
        "duracion_s": round(time.perf_counter() - inicio, 1),
        "tokens": {modelo: {k: u.get(k) for k in ("input_tokens", "output_tokens", "total_tokens")}
                   for modelo, u in uso.usage_metadata.items()},
        "error": error,
        "respuesta": respuesta,
    }
    imprimir("\n" + "=" * 100 + f"\nRESPUESTA FINAL ({'validada' if resumen['aprobada'] else 'SIN validación aprobada'}):\n")
    imprimir(respuesta)
    imprimir("\n" + "-" * 100)
    imprimir(f"Recorrido: {' -> '.join(recorrido)} -> FIN")
    imprimir(f"Pasos del supervisor: {resumen['pasos_supervisor']} | revisiones: {resumen['revisiones'] or 'ninguna'} | "
             f"duración: {resumen['duracion_s']} s | tokens: {resumen['tokens']}")

    if guardar_traza:
        TRAZAS_DIR.mkdir(parents=True, exist_ok=True)
        nombre = nombre_traza or f"traza_{datetime.now():%Y%m%d_%H%M%S}.json"
        ruta = TRAZAS_DIR / nombre
        traza = {
            "resumen": resumen,
            "eventos": eventos,
            "estado_final": {
                "research_findings": _serializable(final.get("research_findings") or []),
                "analysis_results": _serializable(final.get("analysis_results") or []),
                "contributions": _serializable(contribuciones),
            },
        }
        ruta.write_text(json.dumps(traza, ensure_ascii=False, indent=2), encoding="utf-8")
        resumen["traza"] = str(ruta.relative_to(DOCS_DIR.parent))
        imprimir(f"Traza guardada en {resumen['traza']}")
    return resumen


# ---------------------------------------------------------------------------
# Observabilidad opcional (Arize Phoenix)
# ---------------------------------------------------------------------------
def activar_phoenix() -> None:
    """Envía trazas a Phoenix si está corriendo. Nunca rompe la ejecución."""
    import socket

    try:
        with socket.create_connection(("localhost", 6006), timeout=1):
            pass
    except OSError:
        print("AVISO: Phoenix no está corriendo en localhost:6006; se sigue sin --trace.")
        return
    try:
        from openinference.instrumentation.anthropic import AnthropicInstrumentor
        from openinference.instrumentation.langchain import LangChainInstrumentor
        from phoenix.otel import register

        proveedor = register(project_name="orquestador-multiagente", verbose=False)
        LangChainInstrumentor().instrument(tracer_provider=proveedor)
        AnthropicInstrumentor().instrument(tracer_provider=proveedor)
        print("Trazas enviadas a Phoenix: http://localhost:6006 (proyecto 'orquestador-multiagente').")
    except ImportError:
        print("AVISO: faltan paquetes de Phoenix (arize-phoenix-otel, openinference-*); se sigue sin --trace.")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Orquestador multi-agente de análisis de contratos (ConectaNet).")
    parser.add_argument("consulta", help="Pregunta en lenguaje natural.")
    parser.add_argument("--trace", action="store_true", help="Enviar trazas a Arize Phoenix (opcional).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Logs detallados.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if args.trace:
        activar_phoenix()
    try:
        resumen = asyncio.run(ejecutar_consulta(args.consulta))
    except KeyboardInterrupt:
        print("\nInterrumpido.")
        return 130
    except Exception as exc:  # noqa: BLE001 - mensaje controlado, sin traceback ni secretos
        logger.debug("Detalle del error", exc_info=True)
        print(f"\nERROR: {describir_error(exc)}")
        return 1
    return 0 if resumen["error"] is None else 1


if __name__ == "__main__":
    sys.exit(main())
