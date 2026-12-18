"""Herramientas de INVESTIGACIÓN (solo las usa el Investigador).

- buscar_clausulas: búsqueda semántica en Chroma (embeddings de Voyage AI).
- obtener_contrato: texto completo de un contrato, anexos incluidos.
- buscar_indice_inflacion: último dato mensual de IPC o CPI (Tavily o fuente simulada).

Los paquetes pesados (Chroma, Voyage, Tavily) se importan dentro de las
funciones: los tests y el resto del sistema no los necesitan para arrancar.
"""
import logging
import re
from datetime import date
from functools import lru_cache
from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from config import DATA_DIR, get_settings
from tools.common import con_version_async, fallo, ok, segura

logger = logging.getLogger(__name__)

RE_CONTRATO_ID = re.compile(r"^CN-\d{4}-\d{3}$")


# ---------------------------------------------------------------------------
# Índice de contratos (se arma leyendo los .md: no depende del ground truth)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def indice_contratos() -> dict[str, dict[str, str]]:
    """{contrato_id: {"proveedor": ..., "archivo": ...}} a partir de los encabezados."""
    indice: dict[str, dict[str, str]] = {}
    for ruta in sorted(DATA_DIR.glob("*.md")):
        texto = ruta.read_text(encoding="utf-8")
        cid = re.search(r"\*\*Contrato N\.º:\*\* (CN-\d{4}-\d{3})", texto)
        prov = re.search(r"\*\*Proveedor:\*\* (.+)", texto)
        if cid and prov:
            indice[cid.group(1)] = {"proveedor": prov.group(1).strip(), "archivo": ruta.name}
    return indice


def proveedores_validos() -> list[str]:
    return [d["proveedor"] for d in indice_contratos().values()]


def _normalizar_proveedor(nombre: str) -> str | None:
    """'kairos play' -> 'Kairos Play'. None si no es un proveedor conocido."""
    clave = nombre.strip().lower()
    return next((p for p in proveedores_validos() if p.lower() == clave), None)


def referencia(contrato_id: str, seccion: str) -> str:
    """Formato de cita del proyecto: 'CN-2026-003 §5' o 'CN-2026-008 Anexo I'."""
    if seccion.lower().startswith("anexo"):
        return f"{contrato_id} {seccion.split('.')[0]}"
    numero = seccion.split(".")[0]
    return f"{contrato_id} §{numero}"


# ---------------------------------------------------------------------------
# buscar_clausulas
# ---------------------------------------------------------------------------
class BuscarClausulasInput(BaseModel):
    consulta: str = Field(description="Qué buscar, en lenguaje natural. Ej. 'ajuste de precio por inflación'.")
    proveedor: str | None = Field(default=None, description="Nombre exacto del proveedor para filtrar, o null para buscar en todos.")
    k: int = Field(default=4, ge=1, le=10, description="Cantidad de fragmentos a devolver (1 a 10).")


def _buscar(consulta: str, proveedor: str | None, k: int, excluir_anexos: bool) -> dict[str, Any]:
    from vectorstore import abrir_vectorstore

    filtros: list[dict[str, Any]] = []
    if proveedor:
        normalizado = _normalizar_proveedor(proveedor)
        if normalizado is None:
            return fallo(
                f"No hay ningún contrato con el proveedor '{proveedor}'.",
                f"Proveedores con contrato: {', '.join(proveedores_validos())}. "
                "Si el proveedor no está en la lista, informá que no hay información.",
            )
        filtros.append({"proveedor": normalizado})
    if excluir_anexos:
        filtros.append({"es_anexo": False})
    filtro = None if not filtros else filtros[0] if len(filtros) == 1 else {"$and": filtros}

    resultados = abrir_vectorstore().similarity_search_with_relevance_scores(consulta, k=k, filter=filtro)
    fragmentos = [
        {
            "ref": referencia(doc.metadata["contrato_id"], doc.metadata["seccion"]),
            "contrato_id": doc.metadata["contrato_id"],
            "proveedor": doc.metadata["proveedor"],
            "seccion": doc.metadata["seccion"],
            "archivo": doc.metadata["archivo"],
            "score": round(float(score), 3),
            "texto": doc.metadata.get("texto_original", doc.page_content),
        }
        for doc, score in resultados
    ]
    if not fragmentos:
        return fallo("La búsqueda no devolvió fragmentos.", "Reformulá la consulta o quitá el filtro de proveedor.")
    return ok({"consulta": consulta, "fragmentos": fragmentos})


@tool("buscar_clausulas", args_schema=BuscarClausulasInput)
@segura
def buscar_clausulas(consulta: str, proveedor: str | None = None, k: int = 4) -> dict[str, Any]:
    """Busca cláusulas en los contratos de ConectaNet por SIGNIFICADO (búsqueda semántica).

    Cuándo usarla: para encontrar qué contratos tienen una cláusula (ej. "ajuste
    de precio por inflación", "penalidad por rescisión") o para ubicar una
    cláusula de un proveedor puntual (pasá `proveedor`).
    Cuándo NO usarla: para leer un contrato entero o verificar una cláusula
    dudosa (usá obtener_contrato); para datos de inflación (usá buscar_indice_inflacion).
    Devuelve: fragmentos con `ref` (la cita a usar, ej. 'CN-2026-003 §5'),
    contrato_id, proveedor, seccion, score de relevancia (0 a 1) y el texto literal.
    """
    return _buscar(consulta, proveedor, k, excluir_anexos=False)


def crear_buscar_clausulas_sin_anexos():
    """Variante SOLO para la demo de refinamiento: simula una primera búsqueda
    incompleta en la que los anexos no aparecen en el top-k."""

    @tool("buscar_clausulas", args_schema=BuscarClausulasInput)
    @segura
    def buscar_clausulas_demo(consulta: str, proveedor: str | None = None, k: int = 4) -> dict[str, Any]:
        """Busca cláusulas en los contratos de ConectaNet por SIGNIFICADO (búsqueda semántica).

        Devuelve fragmentos con `ref` (la cita a usar), contrato_id, proveedor,
        seccion, score y el texto literal.
        """
        return _buscar(consulta, proveedor, k, excluir_anexos=True)

    return con_version_async(buscar_clausulas_demo)


# ---------------------------------------------------------------------------
# obtener_contrato
# ---------------------------------------------------------------------------
class ObtenerContratoInput(BaseModel):
    contrato_id: str = Field(description="ID del contrato, formato CN-2026-NNN. Ej. 'CN-2026-008'.")


@tool("obtener_contrato", args_schema=ObtenerContratoInput)
@segura
def obtener_contrato(contrato_id: str) -> dict[str, Any]:
    """Devuelve el TEXTO COMPLETO de un contrato, incluidos sus anexos.

    Cuándo usarla: para VERIFICAR una cláusula encontrada con buscar_clausulas,
    cuando una cláusula remite a otra parte del contrato (ej. "según el Anexo I"),
    o cuando el supervisor pide confirmar un dato dudoso o contradictorio.
    Cuándo NO usarla: para descubrir qué contratos tienen una cláusula (es más
    caro: usá buscar_clausulas primero).
    Devuelve: contrato_id, proveedor, la lista de secciones y el texto en Markdown.
    """
    cid = contrato_id.strip().upper()
    if not RE_CONTRATO_ID.match(cid):
        return fallo(f"ID con formato inválido: '{contrato_id}'.", "Usá el formato CN-2026-NNN, ej. CN-2026-003.")
    info = indice_contratos().get(cid)
    if info is None:
        return fallo(f"No existe el contrato {cid}.", f"IDs disponibles: {', '.join(indice_contratos())}.")
    texto = (DATA_DIR / info["archivo"]).read_text(encoding="utf-8")
    secciones = [referencia(cid, s) + f" ({s})" for s in re.findall(r"^## (.+)$", texto, flags=re.M)]
    return ok({"contrato_id": cid, "proveedor": info["proveedor"], "secciones": secciones, "texto": texto})


# ---------------------------------------------------------------------------
# buscar_indice_inflacion
# ---------------------------------------------------------------------------
# Fuente simulada DETERMINISTA: se usa si no hay TAVILY_API_KEY. Los valores
# son ficticios, pero tienen fuente y fecha como un dato real.
INFLACION_SIMULADA: dict[str, dict[str, Any]] = {
    "IPC": {"valor_mensual_pct": 2.3, "periodo": "2026-11", "fuente": "Fuente simulada: INDEC (dato ficticio)",
            "url": "simulado://indec/ipc/2026-11"},
    "CPI": {"valor_mensual_pct": 0.3, "periodo": "2026-11", "fuente": "Fuente simulada: U.S. BLS (dato ficticio)",
            "url": "simulado://bls/cpi/2026-11"},
}

CONSULTA_TAVILY = {
    "IPC": "INDEC IPC inflación mensual último dato porcentaje",
    "CPI": "BLS CPI-U monthly change latest seasonally adjusted percent",
}


class BuscarInflacionInput(BaseModel):
    indice: Literal["IPC", "CPI"] = Field(description="'IPC' (Argentina, contratos en ARS) o 'CPI' (EE.UU., contratos en USD).")


def _simulado(indice: str, motivo: str) -> dict[str, Any]:
    dato = dict(INFLACION_SIMULADA[indice])
    dato.update({"indice": indice, "modo": "simulado", "motivo": motivo, "fecha_consulta": date.today().isoformat()})
    logger.info("Inflación %s: fuente SIMULADA (%s)", indice, motivo)
    return ok(dato)


RE_PORCENTAJE = re.compile(r"(-?\d{1,2}(?:[.,]\d{1,2})?)\s?%")
MESES = ("enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre|"
         "january|february|march|april|may|june|july|august|september|october|november|december")
RE_FECHA = re.compile(rf"\d{{2}}/\d{{2}}/\d{{4}}|\d{{4}}-\d{{2}}(?:-\d{{2}})?|\b(?:{MESES}) (?:de )?\d{{4}}", re.I)
PALABRAS_ULTIMO = ("último", "ultimo", "latest", "most recent")
PALABRAS_MENSUAL = ("mensual", "monthly", "1-month", "m/m", "month")
PALABRAS_ANUAL = ("interanual", "anual", "acumulad", "12 months", "12-month", "year-over", "annual", "y/y")


def elegir_dato_inflacion(resultados: list[dict[str, Any]], anio: int) -> dict[str, Any] | None:
    """Elige, de los resultados web, el porcentaje que mejor parece el ÚLTIMO dato MENSUAL.

    Reglas simples y auditables (antes se tomaba el primer % de la página, y así
    llegaban promedios del año o datos de 2022):
    - solo páginas que mencionan el año actual o el anterior (descarta datos viejos);
    - cada % se puntúa por su contexto: +2 si dice "último", +1 si dice "mensual",
      -3 si dice "anual/interanual/acumulado"; se exige puntaje > 0;
    - el período es la fecha más cercana al valor: antes ("Último dato (01/10/2026): 2,2 %")
      o justo después ("2,2 % en octubre de 2026"); si no hay, published_date.
    """
    mejor: tuple[int, dict[str, Any]] | None = None
    for r in resultados:
        contenido = r.get("content", "")
        if str(anio) not in contenido and str(anio - 1) not in contenido:
            continue
        for m in RE_PORCENTAJE.finditer(contenido):
            valor = float(m.group(1).replace(",", "."))
            if not -5 <= valor <= 30:
                continue
            antes = contenido[max(0, m.start() - 120): m.start()]
            despues = contenido[m.end(): m.end() + 30]
            ventana = (antes + despues).lower()
            puntaje = (2 if any(p in antes.lower() for p in PALABRAS_ULTIMO) else 0) \
                + (1 if any(p in ventana for p in PALABRAS_MENSUAL) else 0) \
                - (3 if any(p in ventana for p in PALABRAS_ANUAL) else 0)
            if puntaje > 0 and (mejor is None or puntaje > mejor[0]):
                fecha = (RE_FECHA.findall(antes) or [None])[-1] or next(iter(RE_FECHA.findall(despues)), None)
                mejor = (puntaje, {
                    "valor_mensual_pct": valor,
                    "periodo": fecha or r.get("published_date") or "no informado por la fuente",
                    "fuente": r.get("title", "Tavily"), "url": r.get("url"),
                    "fragmento": contenido[max(0, m.start() - 150): m.end() + 50],
                })
    return mejor[1] if mejor else None


def _tavily(indice: str) -> dict[str, Any]:
    # langchain-tavily es el paquete vigente: `TavilySearchResults` de
    # langchain_community está deprecada en favor de `TavilySearch`.
    from langchain_tavily import TavilySearch

    hoy = date.today()
    respuesta = TavilySearch(max_results=5, topic="general", time_range="year").invoke(
        {"query": f"{CONSULTA_TAVILY[indice]} {hoy.year}"})
    dato = elegir_dato_inflacion(respuesta.get("results", []), hoy.year)
    if dato is None:
        return _simulado(indice, "Tavily no devolvió un dato mensual reciente e interpretable")
    logger.info("Inflación %s: fuente Tavily (%s)", indice, dato["url"])
    return ok({"indice": indice, "modo": "tavily", **dato, "fecha_consulta": hoy.isoformat()})


@tool("buscar_indice_inflacion", args_schema=BuscarInflacionInput)
@segura
def buscar_indice_inflacion(indice: Literal["IPC", "CPI"]) -> dict[str, Any]:
    """Devuelve el ÚLTIMO dato de inflación MENSUAL (%) del índice pedido, con su fuente y fecha.

    Cuándo usarla: cuando hay que calcular ajustes de precio. Usá 'IPC' para
    contratos que ajustan por IPC (en ARS) y 'CPI' para los que ajustan por CPI (en USD).
    Cuándo NO usarla: para saber si un contrato tiene ajuste (eso está en el contrato).
    Devuelve: indice, valor_mensual_pct, periodo, fuente, url, modo ('tavily' o
    'simulado') y fecha_consulta. Citá siempre la fuente y el período.
    """
    if not get_settings().usa_tavily:
        return _simulado(indice, "no hay TAVILY_API_KEY en el .env")
    try:
        return _tavily(indice)
    except Exception as exc:  # noqa: BLE001 - sin red o sin paquete: se degrada a la simulada
        return _simulado(indice, f"Tavily falló ({type(exc).__name__})")


# Las tres hacen E/S bloqueante (Chroma + Voyage, disco, red de Tavily): en la
# API se ejecutan en un hilo para no frenar el event loop (ver con_version_async).
HERRAMIENTAS_INVESTIGADOR = [con_version_async(h) for h in (buscar_clausulas, obtener_contrato, buscar_indice_inflacion)]
