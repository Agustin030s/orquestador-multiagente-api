"""Genera los 10 contratos FICTICIOS (Markdown) y el ground truth, sin LLM.

Los datos son deterministas: correr el script dos veces produce exactamente
los mismos archivos. Al final se VERIFICA que el ground truth coincida con el
texto generado (se vuelve a leer cada contrato y se extraen los valores).

Casos trampa (para probar a los agentes):
- CN-2026-005 (Mirador TV): menciona la inflación y el IPC... para NEGAR el ajuste.
- CN-2026-008 (Kairos Play): el ajuste no está en la cláusula 5 sino en el ANEXO I.

Uso: python scripts/generate_contracts.py
"""
import json
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "contracts"
GROUND_TRUTH_PATH = BASE_DIR / "eval" / "ground_truth.json"

LEYENDA = "> **DOCUMENTO FICTICIO CON FINES EDUCATIVOS.** Las empresas, cifras y cláusulas son inventadas."
CLIENTE = "ConectaNet S.A."
FRECUENCIAS = {1: "mensual", 3: "trimestral", 6: "semestral", 12: "anual"}

# Cada contrato: los valores que luego se escriben en el texto y en el ground truth.
CONTRATOS: list[dict] = [
    dict(n=1, proveedor="StreamVista", archivo="cn-2026-001_streamvista.md", vigencia=24, renovacion=True,
         moneda="USD", precio=1.20, minimo=50_000, ajuste=dict(indice="CPI", frecuencia=6, tope=3.0),
         pago=30, exclusividad=False, sla=99.5, penalizacion_sla=5, preaviso=90, penalidad_meses=2,
         jurisdiccion="Tribunales Nacionales en lo Comercial de la Ciudad Autónoma de Buenos Aires"),
    dict(n=2, proveedor="CineNova", archivo="cn-2026-002_cinenova.md", vigencia=12, renovacion=True,
         moneda="ARS", precio=950.0, minimo=80_000, ajuste=dict(indice="IPC", frecuencia=3, tope=None),
         pago=45, exclusividad=True, sla=99.0, penalizacion_sla=3, preaviso=60, penalidad_meses=1,
         jurisdiccion="Tribunales Ordinarios de la Ciudad de Córdoba"),
    dict(n=3, proveedor="PantallaSur", archivo="cn-2026-003_pantallasur.md", vigencia=36, renovacion=False,
         moneda="ARS", precio=780.0, minimo=120_000, ajuste=dict(indice="IPC", frecuencia=1, tope=2.0),
         pago=30, exclusividad=False, sla=99.9, penalizacion_sla=8, preaviso=120, penalidad_meses=3,
         jurisdiccion="Tribunales Ordinarios de la Ciudad de Rosario"),
    dict(n=4, proveedor="OndaPlay", archivo="cn-2026-004_ondaplay.md", vigencia=24, renovacion=True,
         moneda="USD", precio=0.95, minimo=40_000, ajuste=None,
         pago=60, exclusividad=False, sla=99.5, penalizacion_sla=4, preaviso=90, penalidad_meses=2,
         jurisdiccion="Tribunales Nacionales en lo Comercial de la Ciudad Autónoma de Buenos Aires"),
    # TRAMPA: menciona inflación/IPC para negar el ajuste.
    dict(n=5, proveedor="Mirador TV", archivo="cn-2026-005_mirador_tv.md", vigencia=12, renovacion=False,
         moneda="ARS", precio=1100.0, minimo=60_000, ajuste=None, trampa="niega_ajuste",
         pago=30, exclusividad=True, sla=99.0, penalizacion_sla=2, preaviso=30, penalidad_meses=1,
         jurisdiccion="Tribunales Ordinarios de la Ciudad de Mendoza"),
    dict(n=6, proveedor="Faro Media", archivo="cn-2026-006_faro_media.md", vigencia=36, renovacion=True,
         moneda="USD", precio=1.50, minimo=30_000, ajuste=dict(indice="CPI", frecuencia=12, tope=4.0),
         pago=30, exclusividad=False, sla=99.7, penalizacion_sla=6, preaviso=180, penalidad_meses=4,
         jurisdiccion="Tribunales Nacionales en lo Comercial de la Ciudad Autónoma de Buenos Aires"),
    dict(n=7, proveedor="Lumen+", archivo="cn-2026-007_lumen_plus.md", vigencia=24, renovacion=False,
         moneda="ARS", precio=690.0, minimo=150_000, ajuste=None,
         pago=30, exclusividad=False, sla=99.0, penalizacion_sla=3, preaviso=60, penalidad_meses=1,
         jurisdiccion="Tribunales Ordinarios de la Ciudad de La Plata"),
    # TRAMPA: el ajuste está en el ANEXO I, no en la cláusula 5.
    dict(n=8, proveedor="Kairos Play", archivo="cn-2026-008_kairos_play.md", vigencia=24, renovacion=True,
         moneda="USD", precio=1.05, minimo=45_000, ajuste=dict(indice="CPI", frecuencia=3, tope=1.5),
         trampa="ajuste_en_anexo",
         pago=30, exclusividad=True, sla=99.5, penalizacion_sla=5, preaviso=90, penalidad_meses=2,
         jurisdiccion="Tribunales Nacionales en lo Comercial de la Ciudad Autónoma de Buenos Aires"),
    dict(n=9, proveedor="Atlas Streaming", archivo="cn-2026-009_atlas_streaming.md", vigencia=12, renovacion=True,
         moneda="ARS", precio=1250.0, minimo=70_000, ajuste=dict(indice="IPC", frecuencia=6, tope=10.0),
         pago=15, exclusividad=False, sla=99.8, penalizacion_sla=7, preaviso=60, penalidad_meses=2,
         jurisdiccion="Tribunales Ordinarios de la Ciudad de Córdoba"),
    dict(n=10, proveedor="Brisa TV", archivo="cn-2026-010_brisa_tv.md", vigencia=12, renovacion=False,
         moneda="USD", precio=0.80, minimo=25_000, ajuste=None,
         pago=45, exclusividad=False, sla=98.5, penalizacion_sla=2, preaviso=30, penalidad_meses=1,
         jurisdiccion="Tribunales Ordinarios de la Ciudad de Salta"),
]

NOMBRE_INDICE = {
    "IPC": "Índice de Precios al Consumidor (IPC) publicado por el INDEC",
    "CPI": "Consumer Price Index (CPI-U) publicado por el U.S. Bureau of Labor Statistics",
}


def contrato_id(c: dict) -> str:
    return f"CN-2026-{c['n']:03d}"


def fmt_num(valor: float, moneda: str) -> str:
    """Precio como aparece en el texto: '1.20' en USD y '950.00' en ARS (punto decimal)."""
    return f"{valor:.2f}"


def fmt_entero(valor: int) -> str:
    return f"{valor:,}".replace(",", ".")  # 50.000 (formato argentino)


def clausula_ajuste(c: dict) -> str:
    a = c["ajuste"]
    if c.get("trampa") == "niega_ajuste":
        return (
            "## 5. Ajuste de precio\n\n"
            "Las partes reconocen el contexto de inflación de la economía local. No obstante, acuerdan "
            "expresamente que el precio pactado en la cláusula 4 es FIJO y NO estará sujeto a ajuste por "
            "inflación, ni por el IPC ni por ningún otro índice, durante toda la vigencia del contrato. "
            "Cualquier modificación de precio requerirá una adenda firmada por ambas partes.\n"
        )
    if c.get("trampa") == "ajuste_en_anexo":
        return (
            "## 5. Ajuste de precio\n\n"
            "El precio por suscriptor podrá actualizarse únicamente conforme al mecanismo detallado en el "
            "Anexo I de este contrato, que forma parte integrante del mismo.\n"
        )
    if a is None:
        return (
            "## 5. Ajuste de precio\n\n"
            "El precio por suscriptor se mantendrá sin variaciones durante la vigencia del contrato. "
            "No se prevé mecanismo de actualización.\n"
        )
    tope = (
        f" Cada ajuste tendrá un tope máximo del {a['tope']:.1f}% respecto del precio vigente."
        if a["tope"] is not None
        else " El ajuste no tendrá tope."
    )
    return (
        "## 5. Ajuste de precio\n\n"
        f"El precio por suscriptor se ajustará con frecuencia {FRECUENCIAS[a['frecuencia']]} (cada "
        f"{a['frecuencia']} {'mes' if a['frecuencia'] == 1 else 'meses'}) según la variación acumulada del "
        f"{NOMBRE_INDICE[a['indice']]} ({a['indice']}) en el período.{tope}\n"
    )


def anexo(c: dict) -> str:
    if c.get("trampa") != "ajuste_en_anexo":
        return ""
    a = c["ajuste"]
    return (
        "\n## Anexo I. Mecanismo de actualización de precios\n\n"
        f"A partir del cuarto mes de vigencia, el precio por suscriptor se ajustará con frecuencia "
        f"{FRECUENCIAS[a['frecuencia']]} (cada {a['frecuencia']} meses) según la variación acumulada del "
        f"{NOMBRE_INDICE[a['indice']]} ({a['indice']}). Cada ajuste tendrá un tope máximo del "
        f"{a['tope']:.1f}% respecto del precio vigente.\n"
    )


def generar_texto(c: dict) -> str:
    cid = contrato_id(c)
    simbolo = "USD" if c["moneda"] == "USD" else "ARS"
    renov = (
        f"Al vencimiento, el contrato se renovará automáticamente por períodos de 12 meses, salvo "
        f"notificación en contrario con {c['preaviso']} días de anticipación."
        if c["renovacion"]
        else "El contrato NO se renovará automáticamente; su continuidad requerirá un nuevo acuerdo."
    )
    exclusividad = (
        f"{c['proveedor']} otorga a {CLIENTE} exclusividad de distribución de su catálogo en el territorio "
        "durante la vigencia."
        if c["exclusividad"]
        else "El presente acuerdo NO es exclusivo: ambas partes pueden celebrar acuerdos similares con terceros."
    )
    return (
        f"# Contrato de distribución de contenidos — {c['proveedor']}\n\n"
        f"{LEYENDA}\n\n"
        f"**Contrato N.º:** {cid}\n"
        f"**Proveedor:** {c['proveedor']}\n"
        f"**Cliente:** {CLIENTE}\n\n"
        "## 1. Objeto\n\n"
        f"{c['proveedor']} licencia a {CLIENTE} la distribución de su servicio de streaming a los "
        f"suscriptores de la red de {CLIENTE}, en el territorio de la República Argentina.\n\n"
        "## 2. Vigencia\n\n"
        f"El contrato tendrá una vigencia de {c['vigencia']} meses contados desde su firma.\n\n"
        "## 3. Renovación\n\n"
        f"{renov}\n\n"
        "## 4. Precio y mínimo garantizado\n\n"
        f"{CLIENTE} abonará a {c['proveedor']} {simbolo} {fmt_num(c['precio'], c['moneda'])} por suscriptor "
        f"activo por mes, con un mínimo garantizado de {fmt_entero(c['minimo'])} suscriptores mensuales.\n\n"
        f"{clausula_ajuste(c)}\n"
        "## 6. Plazo de pago\n\n"
        f"Las facturas se abonarán dentro de los {c['pago']} días corridos desde su recepción.\n\n"
        "## 7. Exclusividad\n\n"
        f"{exclusividad}\n\n"
        "## 8. Niveles de servicio (SLA)\n\n"
        f"{c['proveedor']} garantiza una disponibilidad mensual del {c['sla']:.1f}%. Por cada punto porcentual "
        f"por debajo de ese nivel, {CLIENTE} recibirá un crédito del {c['penalizacion_sla']}% de la factura "
        "del mes afectado.\n\n"
        "## 9. Rescisión\n\n"
        f"Cualquiera de las partes podrá rescindir el contrato sin causa con un preaviso de {c['preaviso']} "
        f"días. La rescisión anticipada sin causa obligará a la parte que rescinde a abonar una penalidad "
        f"equivalente a {c['penalidad_meses']} {'mes' if c['penalidad_meses'] == 1 else 'meses'} del mínimo "
        "garantizado.\n\n"
        "## 10. Jurisdicción\n\n"
        f"Para cualquier controversia, las partes se someten a los {c['jurisdiccion']}.\n"
        f"{anexo(c)}"
    )


def ground_truth(c: dict) -> dict:
    a = c["ajuste"]
    return {
        "contrato_id": contrato_id(c),
        "proveedor": c["proveedor"],
        "archivo": c["archivo"],
        "vigencia_meses": c["vigencia"],
        "renovacion_automatica": c["renovacion"],
        "moneda": c["moneda"],
        "precio_por_suscriptor": c["precio"],
        "minimo_suscriptores": c["minimo"],
        "tiene_ajuste": a is not None,
        "indice": a["indice"] if a else None,
        "frecuencia_meses": a["frecuencia"] if a else None,
        "tope_pct": a["tope"] if a else None,
        "seccion_ajuste": "Anexo I" if c.get("trampa") == "ajuste_en_anexo" else "§5",
        "plazo_pago_dias": c["pago"],
        "exclusividad": c["exclusividad"],
        "sla_pct": c["sla"],
        "penalizacion_sla_pct": c["penalizacion_sla"],
        "preaviso_dias": c["preaviso"],
        "penalidad_meses": c["penalidad_meses"],
        "jurisdiccion": c["jurisdiccion"],
        "trampa": c.get("trampa"),
    }


# ---------------------------------------------------------------------------
# Verificación: se relee cada archivo y se extraen los valores del TEXTO.
# ---------------------------------------------------------------------------
def extraer_del_texto(texto: str) -> dict:
    def buscar(patron: str) -> re.Match:
        m = re.search(patron, texto)
        if not m:
            raise AssertionError(f"No se encontró el patrón: {patron}")
        return m

    secciones = dict(re.findall(r"^## (.+?)\n\n(.+?)(?=\n## |\Z)", texto, flags=re.M | re.S))
    clausula5 = secciones["5. Ajuste de precio"]
    anexo_txt = secciones.get("Anexo I. Mecanismo de actualización de precios", "")
    fuente_ajuste = anexo_txt or clausula5
    m_ajuste = re.search(r"cada (\d+) mes(?:es)?\) según la variación acumulada del .+?\((IPC|CPI)\)", fuente_ajuste)
    m_tope = re.search(r"tope máximo del ([\d.]+)%", fuente_ajuste)
    m_precio = buscar(r"(USD|ARS) ([\d.]+) por suscriptor activo por mes, con un mínimo garantizado de ([\d.]+) suscriptores")
    return {
        "contrato_id": buscar(r"\*\*Contrato N\.º:\*\* (CN-\d{4}-\d{3})").group(1),
        "proveedor": buscar(r"\*\*Proveedor:\*\* (.+)").group(1).strip(),
        "vigencia_meses": int(buscar(r"vigencia de (\d+) meses").group(1)),
        "renovacion_automatica": "NO se renovará" not in secciones["3. Renovación"],
        "moneda": m_precio.group(1),
        "precio_por_suscriptor": float(m_precio.group(2)),
        "minimo_suscriptores": int(m_precio.group(3).replace(".", "")),
        "tiene_ajuste": m_ajuste is not None,
        "indice": m_ajuste.group(2) if m_ajuste else None,
        "frecuencia_meses": int(m_ajuste.group(1)) if m_ajuste else None,
        "tope_pct": float(m_tope.group(1)) if m_tope else None,
        "seccion_ajuste": "Anexo I" if anexo_txt else "§5",
        "plazo_pago_dias": int(buscar(r"dentro de los (\d+) días corridos").group(1)),
        "exclusividad": "NO es exclusivo" not in secciones["7. Exclusividad"],
        "sla_pct": float(buscar(r"disponibilidad mensual del ([\d.]+)%").group(1)),
        "preaviso_dias": int(buscar(r"sin causa con un preaviso de (\d+) días").group(1)),
    }


def verificar(gt: list[dict]) -> list[str]:
    errores: list[str] = []
    for esperado in gt:
        texto = (DATA_DIR / esperado["archivo"]).read_text(encoding="utf-8")
        if "DOCUMENTO FICTICIO CON FINES EDUCATIVOS" not in texto:
            errores.append(f"{esperado['contrato_id']}: falta la leyenda de documento ficticio")
        for campo, valor in extraer_del_texto(texto).items():
            if esperado[campo] != valor:
                errores.append(f"{esperado['contrato_id']}.{campo}: ground truth={esperado[campo]!r}, texto={valor!r}")
    return errores


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    GROUND_TRUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    for c in CONTRATOS:
        (DATA_DIR / c["archivo"]).write_text(generar_texto(c), encoding="utf-8", newline="\n")
    gt = [ground_truth(c) for c in CONTRATOS]
    GROUND_TRUTH_PATH.write_text(json.dumps(gt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    archivos = sorted(DATA_DIR.glob("*.md"))
    print(f"Contratos generados: {len(archivos)} en {DATA_DIR.relative_to(BASE_DIR)}")
    print(f"Con ajuste de precio: {sum(g['tiene_ajuste'] for g in gt)}  |  trampas: "
          + ", ".join(f"{g['contrato_id']} ({g['trampa']})" for g in gt if g["trampa"]))
    errores = verificar(gt)
    if len(archivos) != 10:
        errores.append(f"Se esperaban 10 contratos y hay {len(archivos)}")
    if errores:
        print("ERROR: el ground truth NO coincide con los textos:")
        for e in errores:
            print("  -", e)
        return 1
    print("Verificación OK: el ground truth coincide con el texto de los 10 contratos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
