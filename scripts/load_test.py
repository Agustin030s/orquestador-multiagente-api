"""Prueba de carga: 5 peticiones CONCURRENTES a la API + reporte de latencia y costo.

Uso (con la API corriendo, ver README):
    python scripts/load_test.py                    # deja en espera los jobs con HITL e imprime cómo aprobarlos
    python scripts/load_test.py --auto-approve     # aprueba solo los jobs en espera y completa la corrida
    python scripts/load_test.py --base-url http://localhost:8000 --timeout 900

Qué mide:
- por job: estado final, latencia de punta a punta, tiempo esperando aprobación, tokens y costo;
- agregados: p50/p95 de latencia (con y sin el tiempo de aprobación humana), costo total y promedio;
- que la API NO se bloquee: mientras corren los jobs consulta /health periódicamente y
  registra su latencia (si el event loop se bloqueara, /health tardaría lo mismo que un job).
Guarda todo en results/load_test_<timestamp>.json.
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(BASE_DIR / ".env")

# Cinco consultas distintas del dominio. Las dos últimas disparan el HITL:
# la 4 por costo estimado (regla 2) y la 5 por pedir una acción (regla 1).
# La 3 puede dispararlo por monto (regla 3) según HITL_AMOUNT_THRESHOLD_ARS.
CONSULTAS = [
    "¿Qué penalidad por rescisión anticipada tiene el contrato con CineNova?",
    "¿Qué contratos tienen un tope en el ajuste de precio y cuál es ese tope?",
    "¿Cuánto costará el contrato con StreamVista en los próximos 12 meses con la inflación actual?",
    "¿Qué contratos tienen ajuste por inflación y cuánto costaría cada uno en 12 meses? ¿Cuál conviene renegociar primero?",
    "Calculá cuánto costará el contrato con PantallaSur en 12 meses y registrá una solicitud de renegociación "
    "de su cláusula de ajuste.",
]
TERMINALES = {"DONE", "FAILED", "REJECTED"}


def percentil(valores: list[float], p: float) -> float | None:
    """Percentil con interpolación lineal (como numpy.percentile por defecto)."""
    if not valores:
        return None
    datos = sorted(valores)
    k = (len(datos) - 1) * p / 100
    inferior = int(k)
    superior = min(inferior + 1, len(datos) - 1)
    return round(datos[inferior] + (datos[superior] - datos[inferior]) * (k - inferior), 3)


def _fecha(valor: str | None) -> datetime | None:
    return datetime.fromisoformat(valor) if valor else None


async def seguir_job(cliente: httpx.AsyncClient, consulta: str, args: argparse.Namespace) -> dict[str, Any]:
    """Crea un job y hace polling (con backoff) hasta un estado terminal.
    Con --auto-approve aprueba cada pausa; sin el flag se detiene en AWAITING_APPROVAL."""
    inicio = time.perf_counter()
    r = await cliente.post("/tasks", json={"query": consulta})
    r.raise_for_status()
    job_id = r.json()["job_id"]
    registro: dict[str, Any] = {"job_id": job_id, "consulta": consulta, "aprobaciones": [], "espera_aprobacion_s": 0.0}
    espera, pausa_desde = 0.5, None
    while time.perf_counter() - inicio < args.timeout:
        job = (await cliente.get(f"/tasks/{job_id}")).json()
        estado = job["status"]
        if estado == "AWAITING_APPROVAL":
            pausa_desde = pausa_desde or time.perf_counter()
            if not args.auto_approve:
                break
            await asyncio.sleep(args.approval_delay)  # simula a la persona leyendo el pedido
            pendiente = job["pending_approval"] or {}
            r = await cliente.post(f"/tasks/{job_id}/approve", headers={"X-Approval-Key": args.approval_key},
                                   json={"approved": True, "approver": "load_test", "comment": "aprobación automática"})
            r.raise_for_status()
            registro["espera_aprobacion_s"] += time.perf_counter() - pausa_desde
            registro["aprobaciones"].append({"fase": pendiente.get("fase"), "motivo": pendiente.get("motivo")})
            pausa_desde, espera = None, 0.5
            continue
        if estado in TERMINALES:
            break
        await asyncio.sleep(espera)
        espera = min(espera * 1.5, 5.0)  # backoff: no martillar la API con polling
    else:
        estado = "TIMEOUT_DEL_CLIENTE"
    if pausa_desde:
        registro["espera_aprobacion_s"] += time.perf_counter() - pausa_desde
    total = time.perf_counter() - inicio
    usage = job.get("usage") or {}
    registro.update({
        "estado_final": estado,
        "latencia_total_s": round(total, 2),
        "espera_aprobacion_s": round(registro["espera_aprobacion_s"], 2),
        "latencia_sin_aprobacion_s": round(total - registro["espera_aprobacion_s"], 2),
        "tokens": {m: {k: u.get(k) for k in ("input_tokens", "output_tokens")} for m, u in usage.get("por_modelo", {}).items()},
        "costo_usd": usage.get("costo_estimado_usd"),
        "costo_previo_estimado_usd": usage.get("costo_previo_estimado_usd"),
        "intentos": job.get("attempts"),
        "trace_id": job.get("trace_id"),
        "error": job.get("error"),
        "pending_approval": job.get("pending_approval") if estado == "AWAITING_APPROVAL" else None,
        "inicio_servidor": job.get("created_at"),
        "fin_servidor": job.get("finished_at"),
    })
    return registro


async def vigilar_health(cliente: httpx.AsyncClient, parar: asyncio.Event, intervalo: float) -> list[float | None]:
    """Latencia de /health DURANTE la carga: la prueba de que el event loop no se bloquea."""
    latencias = []
    while not parar.is_set():
        t = time.perf_counter()
        try:
            await cliente.get("/health")
            latencias.append(round((time.perf_counter() - t) * 1000, 1))
        except httpx.HTTPError:
            latencias.append(None)  # /health no respondió
        try:
            await asyncio.wait_for(parar.wait(), timeout=intervalo)
        except TimeoutError:
            pass
    return latencias


def imprimir_reporte(reporte: dict[str, Any]) -> None:
    print("\n" + "=" * 110)
    print(f"{'#':<3}{'estado':<20}{'total s':>9}{'espera s':>10}{'sin esp. s':>11}{'costo USD':>11}  consulta")
    for i, j in enumerate(reporte["jobs"], 1):
        costo = f"{j['costo_usd']:.4f}" if j["costo_usd"] is not None else "-"
        print(f"{i:<3}{j['estado_final']:<20}{j['latencia_total_s']:>9}{j['espera_aprobacion_s']:>10}"
              f"{j['latencia_sin_aprobacion_s']:>11}{costo:>11}  {j['consulta'][:55]}")
    a = reporte["agregados"]
    print("-" * 110)
    print(f"Latencia p50 / p95 (con aprobación):  {a['latencia_p50_s']} s / {a['latencia_p95_s']} s")
    print(f"Latencia p50 / p95 (sin aprobación):  {a['latencia_sin_aprobacion_p50_s']} s / {a['latencia_sin_aprobacion_p95_s']} s")
    print(f"Costo total / promedio por ejecución: USD {a['costo_total_usd']} / USD {a['costo_promedio_usd']}")
    h = a["health"]
    print(f"/health durante la carga: {h['muestras']} muestras, p50 {h['p50_ms']} ms, p95 {h['p95_ms']} ms, máx {h['max_ms']} ms")
    print(f"Estados: {a['estados']}")
    pendientes = [j for j in reporte["jobs"] if j["estado_final"] == "AWAITING_APPROVAL"]
    if pendientes:
        print("\nJobs esperando aprobación. Para aprobarlos a mano (PowerShell: usar curl.exe):")
        for j in pendientes:
            print(f'  curl -X POST {reporte["base_url"]}/tasks/{j["job_id"]}/approve -H "Content-Type: application/json" '
                  f'-H "X-Approval-Key: $APPROVAL_API_KEY" -d "{{\\"approved\\": true, \\"approver\\": \\"yo\\", \\"comment\\": \\"ok\\"}}"')
            print(f"    motivo: {(j['pending_approval'] or {}).get('motivo')}")
    print("\nPhoenix:")
    print(f"  proyecto: {reporte['phoenix']['proyecto']}  ({reporte['phoenix']['url']})")
    print(f"  rango de la corrida (UTC): {reporte['inicio_utc']}  ->  {reporte['fin_utc']}")
    print(f"  (hora local: {reporte['inicio_local']}  ->  {reporte['fin_local']})")


async def main(args: argparse.Namespace) -> int:
    inicio_utc, inicio_local = datetime.now(timezone.utc), datetime.now()
    limites = httpx.Timeout(30.0)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=limites) as cliente:
        try:
            (await cliente.get("/health")).raise_for_status()
        except httpx.HTTPError as exc:
            print(f"La API no responde en {args.base_url} ({type(exc).__name__}). ¿Está levantada? Ver README.")
            return 1
        parar = asyncio.Event()
        vigia = asyncio.create_task(vigilar_health(cliente, parar, args.health_interval))
        print(f"Enviando {len(CONSULTAS)} peticiones concurrentes a {args.base_url} ...")
        jobs = await asyncio.gather(*(seguir_job(cliente, c, args) for c in CONSULTAS))
        parar.set()
        health = await vigia

    fin_utc, fin_local = datetime.now(timezone.utc), datetime.now()
    latencias = [j["latencia_total_s"] for j in jobs]
    sin_aprobacion = [j["latencia_sin_aprobacion_s"] for j in jobs]
    costos = [j["costo_usd"] for j in jobs if j["costo_usd"] is not None]
    health_ok = [h for h in health if h is not None]
    reporte = {
        "base_url": args.base_url,
        "auto_approve": args.auto_approve,
        "inicio_utc": inicio_utc.isoformat(timespec="seconds"),
        "fin_utc": fin_utc.isoformat(timespec="seconds"),
        "inicio_local": inicio_local.isoformat(timespec="seconds"),
        "fin_local": fin_local.isoformat(timespec="seconds"),
        "phoenix": {"proyecto": os.getenv("PHOENIX_PROJECT_NAME", "orquestador-api").split("#")[0].strip(),
                    "url": os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006").split("#")[0].strip()},
        "jobs": jobs,
        "agregados": {
            "latencia_p50_s": percentil(latencias, 50),
            "latencia_p95_s": percentil(latencias, 95),
            "latencia_sin_aprobacion_p50_s": percentil(sin_aprobacion, 50),
            "latencia_sin_aprobacion_p95_s": percentil(sin_aprobacion, 95),
            "costo_total_usd": round(sum(costos), 4),
            "costo_promedio_usd": round(statistics.mean(costos), 4) if costos else None,
            "estados": {e: sum(1 for j in jobs if j["estado_final"] == e) for e in sorted({j["estado_final"] for j in jobs})},
            "health": {"muestras": len(health_ok), "p50_ms": percentil(health_ok, 50), "p95_ms": percentil(health_ok, 95),
                       "max_ms": max(health_ok) if health_ok else None, "errores": len(health) - len(health_ok)},
        },
    }
    carpeta = BASE_DIR / "results"
    carpeta.mkdir(exist_ok=True)
    ruta = carpeta / f"load_test_{fin_local:%Y%m%d_%H%M%S}.json"
    ruta.write_text(json.dumps(reporte, ensure_ascii=False, indent=2), encoding="utf-8")
    imprimir_reporte(reporte)
    print(f"\nReporte guardado en {ruta.relative_to(BASE_DIR)}")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prueba de carga: 5 peticiones concurrentes a la API.")
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--auto-approve", action="store_true", help="Aprobar automáticamente los jobs en espera (HITL).")
    p.add_argument("--approval-key", default=os.getenv("APPROVAL_API_KEY", "").split("#")[0].strip(),
                   help="Por defecto, APPROVAL_API_KEY del .env.")
    p.add_argument("--approval-delay", type=float, default=2.0, help="Segundos que 'tarda el humano' en aprobar.")
    p.add_argument("--timeout", type=float, default=900, help="Tiempo máximo por job (segundos).")
    p.add_argument("--health-interval", type=float, default=2.0, help="Cada cuánto consultar /health (segundos).")
    return p.parse_args()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    argumentos = parse_args()
    if argumentos.auto_approve and not argumentos.approval_key:
        sys.exit("--auto-approve necesita APPROVAL_API_KEY en el .env (o --approval-key).")
    sys.exit(asyncio.run(main(argumentos)))
