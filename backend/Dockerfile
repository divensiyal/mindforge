# Build from the repo root so the sample handbook is included:
#   docker build -f backend/Dockerfile -t mindforge-api .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MINDFORGE_SAMPLES_DIR=/app/data/samples

WORKDIR /app/backend

# Dependencies first: this layer is cached until requirements.txt changes.
COPY backend/requirements.txt .
RUN pip install -r requirements.txt

COPY backend/app ./app
COPY data/samples /app/data/samples

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
# Hosts like Render set $PORT. --proxy-headers so the rate limiter sees real client IPs.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
