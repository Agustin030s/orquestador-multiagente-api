"""Modelos Pydantic de la API: requests, responses y el registro de cada job.

Son el contrato público de la API: FastAPI los usa para validar la entrada,
serializar la salida y generar la documentación OpenAPI (/docs).
"""
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


def ahora_utc() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Ciclo de vida del job
# ---------------------------------------------------------------------------
class JobStatus(StrEnum):
    PENDING = "PENDING"                      # encolado, ningún worker lo tomó todavía
    RUNNING = "RUNNING"                      # un worker está ejecutando el grafo
    AWAITING_APPROVAL = "AWAITING_APPROVAL"  # pausado por el HITL (interrupt)
    DONE = "DONE"                            # terminó bien
    FAILED = "FAILED"                        # terminó con error (nunca queda colgado)
    REJECTED = "REJECTED"                    # un humano rechazó la aprobación


ESTADOS_TERMINALES = frozenset({JobStatus.DONE, JobStatus.FAILED, JobStatus.REJECTED})

# Transiciones válidas. Cualquier otra se rechaza (ej. aprobar un job DONE).
# RUNNING -> RUNNING existe para la recuperación: un job que quedó RUNNING por
# un reinicio se vuelve a tomar (y suma un intento).
TRANSICIONES: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.PENDING: frozenset({JobStatus.RUNNING, JobStatus.FAILED}),
    JobStatus.RUNNING: frozenset({JobStatus.RUNNING, JobStatus.AWAITING_APPROVAL, JobStatus.DONE,
                                  JobStatus.FAILED, JobStatus.REJECTED}),
    JobStatus.AWAITING_APPROVAL: frozenset({JobStatus.RUNNING, JobStatus.FAILED}),
    JobStatus.DONE: frozenset(),
    JobStatus.FAILED: frozenset(),
    JobStatus.REJECTED: frozenset(),
}


class ErrorInfo(BaseModel):
    tipo: str = Field(description="Clase de la excepción, ej. 'TimeoutError'.")
    mensaje: str = Field(description="Mensaje legible, sin traceback ni secretos.")


class Approval(BaseModel):
    approved: bool
    approver: str
    comment: str = ""
    decided_at: datetime = Field(default_factory=ahora_utc)
    # A qué pausa responde: un job puede pausarse más de una vez (presupuesto y acción).
    fase: str | None = None
    interrupt_id: str | None = None


class UsoModelo(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    costo_usd: float | None = Field(default=None, description="None si no hay precio cargado para el modelo.")


class Usage(BaseModel):
    """Tokens reales (UsageMetadataCallbackHandler) y costo estimado PROPIO.

    Sirve para contrastar con el costo que calcula Phoenix a partir de las trazas.
    """

    por_modelo: dict[str, UsoModelo] = Field(default_factory=dict)
    costo_estimado_usd: float = 0.0
    costo_previo_estimado_usd: float | None = Field(
        default=None, description="Estimación ANTES de ejecutar a los especialistas (regla de criticidad 2).")


class JobRecord(BaseModel):
    """Lo que se guarda en el hash de Redis `job:{id}` y devuelve GET /tasks/{id}."""

    job_id: str
    status: JobStatus
    query: str
    created_at: datetime = Field(default_factory=ahora_utc)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    updated_at: datetime = Field(default_factory=ahora_utc)
    result: dict[str, Any] | None = None
    error: ErrorInfo | None = None
    pending_approval: dict[str, Any] | None = Field(default=None, description="Payload del HITL mientras espera.")
    approval: Approval | None = None
    usage: Usage = Field(default_factory=Usage)
    trace_id: str | None = Field(default=None, description="ID de la última traza (Phoenix/OTel).")
    attempts: int = 0


# ---------------------------------------------------------------------------
# Requests y responses
# ---------------------------------------------------------------------------
class TaskCreate(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "query": "¿Cuánto costará el contrato con StreamVista en los próximos 12 meses con la inflación actual?"}]})

    query: str = Field(min_length=10, max_length=2000, description="Consulta en lenguaje natural sobre los contratos.")

    @field_validator("query")
    @classmethod
    def _limpiar(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 10:
            raise ValueError("la consulta es demasiado corta (mínimo 10 caracteres útiles)")
        return v


class TaskAccepted(BaseModel):
    job_id: str
    status: JobStatus
    status_url: str
    idempotent_replay: bool = Field(default=False, description="True si el Idempotency-Key ya existía.")


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"approved": True, "comment": "OK, enviar la solicitud.", "approver": "compras@conectanet"}]})

    approved: bool
    comment: str = Field(default="", max_length=1000)
    approver: str = Field(min_length=1, max_length=200, description="Quién decide (queda auditado).")


class TaskList(BaseModel):
    items: list[JobRecord]
    total: int


class HealthComponent(BaseModel):
    ok: bool
    detalle: str = ""


class Health(BaseModel):
    status: str = Field(description="'ok' si Redis y el checkpointer responden; si no, 'degraded'.")
    redis: HealthComponent
    checkpointer: HealthComponent
    observabilidad: HealthComponent
    workers_activos: int
    jobs_en_cola: int | None = None


class ErrorResponse(BaseModel):
    """Formato UNIFORME de todos los errores de la API."""

    error: str = Field(description="Código corto, ej. 'not_found', 'conflict', 'unauthorized'.")
    detail: Any = Field(description="Mensaje legible (o la lista de errores de validación).")
