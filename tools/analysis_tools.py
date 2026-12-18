"""Herramientas de ANÁLISIS (solo las usa el Analista).

Todos los cálculos se hacen en Python, NUNCA a cargo del LLM: un modelo de
lenguaje puede "redondear" o inventar un número con total seguridad. El LLM
decide QUÉ calcular; la herramienta calcula.

Las funciones puras (`ajustar_precios`, `proyectar`, ...) se testean sin LLM;
los `@tool` solo validan la entrada y envuelven el resultado.
"""
from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError, model_validator

from tools.common import fallo, ok, segura


# ---------------------------------------------------------------------------
# Funciones puras
# ---------------------------------------------------------------------------
def _precios_exactos(precio: float, inflacion_mensual: float, frecuencia_meses: int, tope_pct: float | None, meses: int) -> tuple[list[float], float, float]:
    """Precios SIN redondear (redondear el unitario antes de multiplicar por miles
    de suscriptores acumula error). Devuelve (precios, inflación acumulada %, ajuste aplicado %)."""
    i = inflacion_mensual / 100
    acumulada_pct = ((1 + i) ** frecuencia_meses - 1) * 100
    aplicado_pct = min(acumulada_pct, tope_pct) if tope_pct is not None else acumulada_pct
    precios, vigente = [], precio
    for mes in range(1, meses + 1):
        if mes > 1 and (mes - 1) % frecuencia_meses == 0:
            vigente *= 1 + aplicado_pct / 100
        precios.append(vigente)
    return precios, acumulada_pct, aplicado_pct


def ajustar_precios(
    precio: float, inflacion_mensual: float, frecuencia_meses: int, tope_pct: float | None = None, meses: int = 12
) -> dict[str, Any]:
    """Precio de cada mes con ajustes periódicos por inflación acumulada.

    Regla: los primeros `frecuencia_meses` meses se paga el precio base. Al
    empezar cada nuevo período se aplica la inflación ACUMULADA del período
    anterior, (1 + i)^frecuencia - 1, limitada por el tope (si lo hay).
    Ej. frecuencia 3 => ajustes al inicio de los meses 4, 7 y 10.
    """
    precios, acumulada_pct, aplicado_pct = _precios_exactos(precio, inflacion_mensual, frecuencia_meses, tope_pct, meses)
    ajustes = [
        {
            "mes": mes,
            "inflacion_acumulada_pct": round(acumulada_pct, 4),
            "ajuste_aplicado_pct": round(aplicado_pct, 4),
            "tope_aplicado": tope_pct is not None and acumulada_pct > tope_pct,
            "precio_nuevo": round(precios[mes - 1], 4),
        }
        for mes in range(2, meses + 1)
        if (mes - 1) % frecuencia_meses == 0
    ]
    return {
        "precios_mensuales": [round(p, 4) for p in precios],
        "ajustes": ajustes,
        "precio_inicial": round(precio, 4),
        "precio_final": round(precios[-1], 4),
        "incremento_precio_pct": round((precios[-1] / precio - 1) * 100, 2),
    }


def proyectar(precio: float, suscriptores: int, meses: int, ajuste: "AjusteInput | None" = None) -> dict[str, Any]:
    """Costo total de `meses` meses: suma de (precio del mes x suscriptores)."""
    ajustes: list[dict[str, Any]] = []
    if ajuste is None:
        precios = [precio] * meses
    else:
        precios, _, _ = _precios_exactos(precio, ajuste.inflacion_mensual, ajuste.frecuencia_meses, ajuste.tope_pct, meses)
        # Detalle explícito de cada ajuste: así nadie tiene que "deducir" desde qué mes ajusta.
        ajustes = ajustar_precios(precio, ajuste.inflacion_mensual, ajuste.frecuencia_meses, ajuste.tope_pct, meses)["ajustes"]
    sin_ajuste = precio * suscriptores * meses
    con_ajuste = sum(p * suscriptores for p in precios)
    return {
        "meses": meses,
        "suscriptores": suscriptores,
        "costo_sin_ajuste": round(sin_ajuste, 2),
        "costo_proyectado": round(con_ajuste, 2),
        "diferencia": round(con_ajuste - sin_ajuste, 2),
        "incremento_pct": round((con_ajuste / sin_ajuste - 1) * 100, 2) if sin_ajuste else 0.0,
        "precio_final": round(precios[-1], 4),
        "ajustes": [
            # 4 decimales: con 2, un 1,2048 % se leía "1,2 %" y quien rehiciera la cuenta no llegaba al total.
            {"mes": a["mes"], "ajuste_aplicado_pct": round(a["ajuste_aplicado_pct"], 4), "tope_aplicado": a["tope_aplicado"]}
            for a in ajustes
        ],
        "regla": "precio base en los primeros `frecuencia` meses; cada ajuste aplica al inicio del período siguiente",
    }


# ---------------------------------------------------------------------------
# Esquemas de entrada
# ---------------------------------------------------------------------------
class CalcularAjusteInput(BaseModel):
    precio: float = Field(gt=0, description="Precio inicial por suscriptor.")
    inflacion_mensual: float = Field(ge=-5, le=50, description="Inflación MENSUAL en %, ej. 2.3 (no 0.023).")
    frecuencia_meses: int = Field(ge=1, le=12, description="Cada cuántos meses se ajusta: 1, 3, 6 o 12.")
    tope_pct: float | None = Field(default=None, ge=0, description="Tope por ajuste en %, o null si no tiene.")
    meses: int = Field(default=12, ge=1, le=60, description="Horizonte en meses.")


class AjusteInput(BaseModel):
    inflacion_mensual: float = Field(ge=-5, le=50, description="Inflación MENSUAL en %, ej. 2.3.")
    frecuencia_meses: int = Field(ge=1, le=12, description="Cada cuántos meses se ajusta.")
    tope_pct: float | None = Field(default=None, ge=0, description="Tope por ajuste en %, o null.")


class ProyectarCostoInput(BaseModel):
    precio: float = Field(gt=0, description="Precio inicial por suscriptor y por mes.")
    suscriptores: int = Field(gt=0, description="Suscriptores por mes (si no se indica otro, el mínimo garantizado).")
    meses: int = Field(default=12, ge=1, le=60)
    ajuste: AjusteInput | None = Field(default=None, description="Parámetros de ajuste; null si el contrato NO ajusta.")


class ResultadoComparable(BaseModel):
    contrato_id: str
    proveedor: str
    moneda: Literal["ARS", "USD"]
    costo_sin_ajuste: float = Field(gt=0)
    costo_proyectado: float = Field(gt=0)
    tiene_tope: bool


class CompararContratosInput(BaseModel):
    resultados: list[ResultadoComparable] = Field(min_length=1, description="Un elemento por contrato, con los valores de proyectar_costo.")


class DatosContratoInput(BaseModel):
    """Entrada flexible: el Analista pasa lo que tenga, aunque falten campos."""

    contrato_id: str | None = None
    proveedor: str | None = None
    precio_por_suscriptor: float | None = None
    moneda: str | None = None
    minimo_suscriptores: int | None = None
    tiene_ajuste: bool | None = None
    indice: str | None = None
    frecuencia_meses: int | None = None
    tope_pct: float | None = None


class DatosContratoValidos(BaseModel):
    """Lo que tiene que cumplir un contrato para poder proyectarlo."""

    contrato_id: str = Field(pattern=r"^CN-\d{4}-\d{3}$")
    proveedor: str = Field(min_length=1)
    precio_por_suscriptor: float = Field(gt=0)
    moneda: Literal["ARS", "USD"]
    minimo_suscriptores: int = Field(gt=0)
    tiene_ajuste: bool
    indice: Literal["IPC", "CPI"] | None = None
    frecuencia_meses: Literal[1, 3, 6, 12] | None = None
    tope_pct: float | None = Field(default=None, gt=0, le=100)

    @model_validator(mode="after")
    def coherencia(self) -> "DatosContratoValidos":
        if self.tiene_ajuste and (self.indice is None or self.frecuencia_meses is None):
            raise ValueError("si tiene_ajuste es true, indice y frecuencia_meses son obligatorios")
        if not self.tiene_ajuste and (self.indice or self.frecuencia_meses or self.tope_pct):
            raise ValueError("si tiene_ajuste es false, no puede haber indice, frecuencia_meses ni tope_pct")
        if self.indice == "IPC" and self.moneda == "USD" or self.indice == "CPI" and self.moneda == "ARS":
            raise ValueError(f"índice {self.indice} poco habitual para moneda {self.moneda}: verificar")
        return self


def validar_datos(datos: DatosContratoInput) -> dict[str, Any]:
    """Valida que los datos alcancen para proyectar. Devuelve faltantes e incoherencias."""
    crudos = datos.model_dump()
    obligatorios = ["contrato_id", "proveedor", "precio_por_suscriptor", "moneda", "minimo_suscriptores", "tiene_ajuste"]
    faltantes = [c for c in obligatorios if crudos[c] is None]
    if crudos["tiene_ajuste"]:
        faltantes += [c for c in ("indice", "frecuencia_meses") if crudos[c] is None]
    incoherencias: list[str] = []
    try:
        DatosContratoValidos(**{k: v for k, v in crudos.items() if v is not None})
    except ValidationError as exc:
        for e in exc.errors():
            campo = ".".join(str(p) for p in e["loc"])
            # Los "campo obligatorio" ya están en faltantes; el resto son incoherencias.
            if e["type"] != "missing":
                incoherencias.append(f"{campo or 'datos'}: {e['msg'].removeprefix('Value error, ')}")
    return {
        "contrato_id": crudos["contrato_id"],
        "completo": not faltantes and not incoherencias,
        "faltantes": faltantes,
        "incoherencias": incoherencias,
    }


# ---------------------------------------------------------------------------
# Herramientas
# ---------------------------------------------------------------------------
@tool("calcular_ajuste", args_schema=CalcularAjusteInput)
@segura
def calcular_ajuste(
    precio: float, inflacion_mensual: float, frecuencia_meses: int, tope_pct: float | None = None, meses: int = 12
) -> dict[str, Any]:
    """Calcula el precio por suscriptor MES A MES con ajustes periódicos por inflación y tope.

    Cuándo usarla: para mostrar cómo evoluciona el precio unitario de UN
    contrato con ajuste (en qué meses se ajusta, cuánto y si pega el tope).
    Cuándo NO usarla: para costos totales (usá proyectar_costo, que ya incluye
    el ajuste) ni para contratos sin ajuste.
    Devuelve: precios_mensuales, ajustes (mes, % aplicado, si se aplicó el tope),
    precio_inicial, precio_final e incremento_precio_pct.
    """
    return ok(ajustar_precios(precio, inflacion_mensual, frecuencia_meses, tope_pct, meses))


@tool("proyectar_costo", args_schema=ProyectarCostoInput)
@segura
def proyectar_costo(precio: float, suscriptores: int, meses: int = 12, ajuste: AjusteInput | dict | None = None) -> dict[str, Any]:
    """Proyecta el COSTO TOTAL de un contrato en N meses (precio x suscriptores, mes a mes).

    Cuándo usarla: para cada contrato del que se pida costo; con `ajuste` si el
    contrato ajusta precio (inflación mensual, frecuencia y tope), con
    ajuste=null si no ajusta. Podés llamarla varias veces EN PARALELO, una por contrato.
    Cuándo NO usarla: si faltan el precio o los suscriptores (validá antes con
    validar_datos_contrato).
    Devuelve: costo_sin_ajuste, costo_proyectado, diferencia, incremento_pct, precio_final y
    ajustes (en qué MES se aplicó cada ajuste, el % aplicado y si se aplicó el tope).
    """
    if isinstance(ajuste, dict):
        ajuste = AjusteInput(**ajuste)
    return ok(proyectar(precio, suscriptores, meses, ajuste))


@tool("comparar_contratos", args_schema=CompararContratosInput)
@segura
def comparar_contratos(resultados: list[ResultadoComparable | dict]) -> dict[str, Any]:
    """Ordena contratos por PRIORIDAD DE RENEGOCIACIÓN con criterios explícitos.

    Cuándo usarla: después de proyectar_costo, cuando la consulta pide comparar
    o decidir cuál renegociar primero. Pasá un elemento por contrato.
    Cuándo NO usarla: con un solo contrato o sin proyecciones previas.
    Criterios (en orden): 1) mayor incremento % por ajuste en el horizonte
    (compara monedas distintas sin tipo de cambio); 2) a igual incremento,
    primero el que NO tiene tope; 3) mayor diferencia absoluta.
    Devuelve: ranking (posicion, contrato_id, incremento_pct, ...) y los criterios.
    """
    filas = [r if isinstance(r, ResultadoComparable) else ResultadoComparable(**r) for r in resultados]
    calculadas = [
        {
            **f.model_dump(),
            "diferencia": round(f.costo_proyectado - f.costo_sin_ajuste, 2),
            "incremento_pct": round((f.costo_proyectado / f.costo_sin_ajuste - 1) * 100, 2),
        }
        for f in filas
    ]
    calculadas.sort(key=lambda r: (-r["incremento_pct"], r["tiene_tope"], -r["diferencia"]))
    for posicion, fila in enumerate(calculadas, start=1):
        fila["posicion"] = posicion
    return ok({
        "ranking": calculadas,
        "criterios": [
            "1) mayor incremento % del costo por ajuste (independiente de la moneda)",
            "2) a igual incremento, primero el contrato SIN tope",
            "3) mayor diferencia absoluta en su moneda",
        ],
    })


@tool("validar_datos_contrato", args_schema=DatosContratoInput)
@segura
def validar_datos_contrato(**datos: Any) -> dict[str, Any]:
    """Valida que los datos extraídos de UN contrato estén completos y sean coherentes ANTES de calcular.

    Cuándo usarla: siempre, una vez por contrato, antes de proyectar_costo
    (podés validar varios contratos en paralelo).
    Reglas: precio > 0, moneda ARS o USD, mínimo de suscriptores > 0; si
    tiene_ajuste es true, indice y frecuencia_meses son obligatorios; si es
    false, no puede haber índice ni tope; IPC va con ARS y CPI con USD.
    Devuelve: completo (bool), faltantes (campos que hay que pedirle al
    Investigador) e incoherencias. Si completo es false, NO calcules ese
    contrato: reportalo como dato faltante.
    """
    return ok(validar_datos(DatosContratoInput(**datos)))


HERRAMIENTAS_ANALISTA = [validar_datos_contrato, calcular_ajuste, proyectar_costo, comparar_contratos]
