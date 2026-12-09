# Build from the repo root so the sample handbook and benchmarks are included:
#   docker build -f backend/Dockerfile -t mindforge-api .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MINDFORGE_SAMPLES_DIR=/app/data/samples \
    MINDFORGE_BENCHMARKS_DIR=/app/data/benchmarks \
    MINDFORGE_EMBEDDER=fastembed \
    FASTEMBED_CACHE_PATH=/app/models

WORKDIR /app/backend

# Dependencies first: these layers stay cached until the requirements change.
COPY backend/requirements.txt backend/requirements-embeddings.txt ./
RUN pip install -r requirements.txt -r requirements-embeddings.txt

# Bake the embedding model into the image so the server never downloads at startup.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/models')"

COPY backend/app ./app
COPY data/samples /app/data/samples
COPY data/benchmarks /app/data/benchmarks

RUN useradd --create-home --uid 1000 app && chown -R app /app/models
USER app

EXPOSE 8000
# Hosts like Render set $PORT. --proxy-headers so the rate limiter sees real client IPs.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
