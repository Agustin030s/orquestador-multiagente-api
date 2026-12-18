"""API REST de producción del orquestador multi-agente (Pre-entrega 7).

Módulos:
- main.py: FastAPI (endpoints, lifespan, arranque de los workers in-process).
- worker.py: consume la cola de Redis y ejecuta el grafo; actualiza el estado del job.
- graph.py: el orquestador del M6 + nodos de HITL, compilado con AsyncRedisSaver.
- hitl.py: reglas de criticidad, nodos de aprobación/acción y lógica de /approve.
- job_store.py: estado de los jobs en Redis (redis.asyncio, transacciones).
- observability.py: Phoenix (por defecto) o LangSmith; spans propios y costo.
- schemas.py: modelos Pydantic de request/response y JobRecord.

El núcleo del M6 (state.py, agents/, tools/, graph.py de la raíz...) se importa
con imports ABSOLUTOS: `graph` es el grafo del M6 y `app.graph` el de la API.
"""
