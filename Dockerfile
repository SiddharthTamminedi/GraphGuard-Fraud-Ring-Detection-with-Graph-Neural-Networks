FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRAPHGUARD_ARTIFACT_DIR=/app/artifacts/latest \
    GRAPHGUARD_ALERT_LOG_PATH=/app/logs/alerts.jsonl

WORKDIR /app

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src
COPY scripts ./scripts

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[ui]"

RUN mkdir -p /app/artifacts /app/logs && \
    python scripts/train.py --config configs/default.yaml --artifact-dir /app/artifacts/latest

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "graphguard.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
