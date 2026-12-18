"""Estado de los jobs y la cola, en Redis (SIEMPRE con redis.asyncio).

Claves que usa:
- job:{id}                  hash con el JobRecord (un campo JSON por atributo), con TTL.
- jobs:status:{ESTADO}      set con los IDs en cada estado (para GET /tasks?status=...).
- queue:tasks               lista: la API hace LPUSH y los workers BRPOP (FIFO).
- idem:{Idempotency-Key}    job_id creado con esa key (evita duplicar si el cliente reintenta).
- lock:job:{id}             "lease" del worker que está procesando el job.

Por qué el cliente async: dentro de un endpoint o de un worker, una llamada
síncrona a Redis bloquearía el event loop y frenaría TODAS las peticiones.
"""
import json
import logging
import uuid
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import WatchError

from app.observability import trazado
from app.schemas import TRANSICIONES, JobRecord, JobStatus, ahora_utc

logger = logging.getLogger(__name__)


class JobNoEncontrado(LookupError):
    pass


class TransicionInvalida(ValueError):
    def __init__(self, job_id: str, actual: JobStatus, nuevo: JobStatus):
        super().__init__(f"El job {job_id} está en {actual.value}: no puede pasar a {nuevo.value}.")
        self.actual = actual
        self.nuevo = nuevo


def _a_hash(campos: dict[str, Any]) -> dict[str, str]:
    """Cada atributo se guarda como JSON: así el hash se puede leer campo a campo
    (HGET job:x status) y se actualiza solo lo que cambia."""
    return {k: json.dumps(v, ensure_ascii=False, default=str) for k, v in campos.items()}


def _de_hash(datos: dict[str, str]) -> JobRecord:
    return JobRecord.model_validate({k: json.loads(v) for k, v in datos.items()})


class JobStore:
    def __init__(self, redis: Redis, *, ttl_seconds: int, queue_key: str = "queue:tasks"):
        # El cliente debe crearse con decode_responses=True (strings, no bytes).
        self.redis = redis
        self.ttl = ttl_seconds
        self.queue_key = queue_key

    @staticmethod
    def clave(job_id: str) -> str:
        return f"job:{job_id}"

    @staticmethod
    def clave_estado(status: JobStatus) -> str:
        return f"jobs:status:{status.value}"

    # ------------------------------------------------------------------ crear
    @trazado("job_store.crear", solo_con_padre=True)
    async def crear(self, query: str, idempotency_key: str | None = None) -> tuple[JobRecord, bool]:
        """Crea el job en PENDING. Devuelve (job, creado).

        Con Idempotency-Key: `SET idem:{key} job_id NX` es atómico; si la key ya
        existía, se devuelve el job original (creado=False) y NO se encola otro.
        """
        job_id = uuid.uuid4().hex
        if idempotency_key:
            reservado = await self.redis.set(f"idem:{idempotency_key}", job_id, nx=True, ex=self.ttl)
            if not reservado:
                existente_id = await self.redis.get(f"idem:{idempotency_key}")
                existente = await self.obtener(existente_id) if existente_id else None
                if existente is not None:
                    return existente, False
                # La key apuntaba a un job que ya expiró: se reutiliza para el nuevo.
                await self.redis.set(f"idem:{idempotency_key}", job_id, ex=self.ttl)

        job = JobRecord(job_id=job_id, status=JobStatus.PENDING, query=query)
        # MULTI/EXEC: el hash, su TTL, el índice por estado y el encolado van juntos.
        # Si se cae algo en el medio, no queda un job "creado" pero sin encolar.
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(self.clave(job_id), mapping=_a_hash(job.model_dump(mode="json")))
            pipe.expire(self.clave(job_id), self.ttl)
            pipe.sadd(self.clave_estado(JobStatus.PENDING), job_id)
            pipe.lpush(self.queue_key, job_id)
            await pipe.execute()
        return job, True

    # ------------------------------------------------------------------ leer
    async def obtener(self, job_id: str) -> JobRecord | None:
        datos = await self.redis.hgetall(self.clave(job_id))
        return _de_hash(datos) if datos else None

    @trazado("job_store.listar", solo_con_padre=True)
    async def listar(self, status: JobStatus | None = None, limite: int = 50) -> list[JobRecord]:
        estados = [status] if status else list(JobStatus)
        ids: list[str] = []
        for e in estados:
            ids += list(await self.redis.smembers(self.clave_estado(e)))
        async with self.redis.pipeline(transaction=False) as pipe:
            for job_id in ids:
                pipe.hgetall(self.clave(job_id))
            filas = await pipe.execute()
        jobs, vencidos = [], []
        for job_id, datos in zip(ids, filas):
            if datos:
                jobs.append(_de_hash(datos))
            else:
                vencidos.append(job_id)  # el hash expiró por TTL: se limpia el índice
        if vencidos:
            for e in estados:
                await self.redis.srem(self.clave_estado(e), *vencidos)
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs[:limite]

    async def ids_en_estado(self, status: JobStatus) -> list[str]:
        return list(await self.redis.smembers(self.clave_estado(status)))

    # ------------------------------------------------------------------ escribir
    @trazado("job_store.transicionar", solo_con_padre=True)
    async def transicionar(
        self, job_id: str, nuevo: JobStatus, *, desde: set[JobStatus] | None = None, **campos: Any
    ) -> JobRecord:
        """Cambia el estado validando la transición, de forma ATÓMICA.

        `desde` exige además un estado de origen concreto (ej. /approve solo vale
        desde AWAITING_APPROVAL, aunque RUNNING -> RUNNING sea válido en general).

        WATCH + MULTI/EXEC (transacción optimista): si otro worker o la API
        modifican el job entre la lectura y la escritura, EXEC falla con
        WatchError y se reintenta con el valor nuevo. Así dos procesos nunca se
        pisan (ej. dos /approve simultáneos: uno gana y el otro recibe 409).
        """
        def cambios(actual: JobRecord) -> dict[str, Any]:
            if nuevo not in TRANSICIONES[actual.status] or (desde is not None and actual.status not in desde):
                raise TransicionInvalida(job_id, actual.status, nuevo)
            ahora = ahora_utc()
            resultado: dict[str, Any] = {"status": nuevo, **campos}
            if nuevo == JobStatus.RUNNING and actual.started_at is None:
                resultado.setdefault("started_at", ahora)
            if nuevo in (JobStatus.DONE, JobStatus.FAILED, JobStatus.REJECTED):
                resultado.setdefault("finished_at", ahora)
            return resultado

        return await self._modificar(job_id, cambios)

    @trazado("job_store.actualizar", solo_con_padre=True)
    async def actualizar(self, job_id: str, **campos: Any) -> JobRecord:
        """Actualiza campos SIN cambiar el estado (ej. el uso de tokens o el trace_id)."""
        return await self._modificar(job_id, lambda actual: dict(campos))

    async def _modificar(self, job_id: str, calcular_cambios: Any) -> JobRecord:
        clave = self.clave(job_id)
        for _ in range(10):
            async with self.redis.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(clave)  # a partir de acá, si alguien escribe la clave, EXEC falla
                    datos = await pipe.hgetall(clave)
                    if not datos:
                        raise JobNoEncontrado(job_id)
                    actual = _de_hash(datos)
                    cambios = {**calcular_cambios(actual), "updated_at": ahora_utc()}
                    actualizado = actual.model_copy(update=cambios)
                    pipe.multi()
                    # Solo se reescriben los campos que cambiaron.
                    pipe.hset(clave, mapping=_a_hash(actualizado.model_dump(mode="json", include=set(cambios))))
                    pipe.expire(clave, self.ttl)
                    if actual.status != actualizado.status:
                        pipe.srem(self.clave_estado(actual.status), job_id)
                        pipe.sadd(self.clave_estado(actualizado.status), job_id)
                    await pipe.execute()
                    return actualizado
                except WatchError:
                    logger.debug("Conflicto concurrente al actualizar %s: se reintenta", job_id)
        raise RuntimeError(f"No se pudo actualizar el job {job_id} (demasiados conflictos concurrentes).")

    # ------------------------------------------------------------------ cola
    async def encolar(self, job_id: str) -> None:
        await self.redis.lpush(self.queue_key, job_id)

    async def desencolar(self, timeout: int = 1) -> str | None:
        """BRPOP async: el worker espera sin bloquear el loop (el await cede el control).
        El timeout corto permite revisar seguido si hay que apagarse."""
        resultado = await self.redis.brpop([self.queue_key], timeout=timeout)
        return resultado[1] if resultado else None

    async def largo_cola(self) -> int:
        return int(await self.redis.llen(self.queue_key))

    # ------------------------------------------------------------------ locks
    async def tomar_lock(self, job_id: str, dueno: str, ttl_seconds: int) -> bool:
        """Lease con SET NX EX: si el mismo job llega dos veces a la cola (ej. por la
        recuperación tras un reinicio), solo UN worker lo procesa. Si el worker muere,
        el lease vence solo y otro puede retomarlo."""
        return bool(await self.redis.set(f"lock:job:{job_id}", dueno, nx=True, ex=ttl_seconds))

    async def liberar_lock(self, job_id: str, dueno: str) -> None:
        # Solo lo libera su dueño (si venció y lo tomó otro, no se toca).
        if await self.redis.get(f"lock:job:{job_id}") == dueno:
            await self.redis.delete(f"lock:job:{job_id}")
