# Multi-stage lean uv + Python 3.12 container for Cupel FastAPI B2B Portal
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable


FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PORT=8000 \
    CUPEL_DATA_DIR=/app/data/pit \
    CUPEL_ARTIFACTS_DIR=/app/artifacts

RUN groupadd --system cupel && useradd --system --gid cupel --create-home cupel

WORKDIR /app

COPY --from=builder --chown=cupel:cupel /app/.venv /app/.venv
COPY --from=builder --chown=cupel:cupel /app/src /app/src

RUN mkdir -p /app/data/pit /app/artifacts && chown -R cupel:cupel /app/data /app/artifacts

USER cupel

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn cupel.api.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
