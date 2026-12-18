# Imagen de la API (y del worker: misma imagen, otro comando).
FROM python:3.12-slim

# Sin .pyc, logs sin buffer (se ven al instante en `docker compose logs`) y pip sin caché.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Usuario sin privilegios: si alguien explotara la app, no sería root dentro del contenedor.
# Con HOME propio: Voyage descarga su tokenizer de Hugging Face a ~/.cache.
RUN useradd --create-home --uid 1000 app

# Primero solo requirements.txt: si el código cambia pero las dependencias no,
# Docker reutiliza esta capa (la más lenta) y el build tarda segundos.
COPY requirements.txt .
RUN pip install -r requirements.txt

# El código. El .env NO se copia (.dockerignore): las keys llegan por env_file en
# docker-compose, nunca quedan dentro de la imagen.
COPY --chown=app:app . .

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import httpx, sys; sys.exit(0 if httpx.get('http://localhost:8000/health', timeout=4).status_code == 200 else 1)"

# Un solo proceso uvicorn: los workers de la cola corren como tareas asyncio
# dentro de él (WORKER_CONCURRENCY) y/o en el servicio `worker` aparte.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
