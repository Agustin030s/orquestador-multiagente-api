"""Exporta los grafos: el del M6 (docs/graph.mmd/.png) y el de la API con HITL
(docs/graph_api.mmd/.png).

- draw_mermaid() genera el texto SIN red (es lo que se pega en el README).
- draw_mermaid_png() usa por defecto el servicio externo mermaid.ink: si no
  hay red, se avisa y se conserva el .mmd.
No necesita API keys: el grafo se arma con LLMs vacíos (nunca se ejecuta).

Uso: python scripts/export_graph.py            # ambos grafos
     python scripts/export_graph.py --sin-png  # solo Mermaid (sin red)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DOCS_DIR, get_api_settings, get_settings  # noqa: E402
from graph import build_graph  # noqa: E402
from llm import LLMs  # noqa: E402


def exportar(grafo, nombre: str, png: bool) -> None:
    mermaid = grafo.draw_mermaid()
    (DOCS_DIR / f"{nombre}.mmd").write_text(mermaid, encoding="utf-8", newline="\n")
    print(f"Mermaid guardado en docs/{nombre}.mmd:\n\n{mermaid}")
    if not png:
        return
    try:
        (DOCS_DIR / f"{nombre}.png").write_bytes(grafo.draw_mermaid_png())
        print(f"PNG guardado en docs/{nombre}.png (renderizado con mermaid.ink).")
    except Exception as exc:  # noqa: BLE001 - sin red el PNG es opcional
        print(f"AVISO: no se pudo generar docs/{nombre}.png ({type(exc).__name__}). El .mmd sí se guardó.")


def main() -> int:
    from app.graph import build_api_graph

    sys.stdout.reconfigure(encoding="utf-8")
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    png = "--sin-png" not in sys.argv
    exportar(build_graph(llms=LLMs.vacios()).get_graph(), "graph", png)
    # Grafo de la API: sin checkpointer ni Redis (solo se dibuja, nunca se ejecuta).
    api = build_api_graph(None, LLMs.vacios(), get_settings(), get_api_settings(), redis=None)
    exportar(api.get_graph(), "graph_api", png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
