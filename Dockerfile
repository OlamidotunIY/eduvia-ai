# ==============================================================================
# Eduvia AI Service - Production Dockerfile (Python 3.12 + uv)
# ==============================================================================

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.14 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install runtime dependencies without dev extras
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY config ./config
COPY README.md ./
RUN uv sync --frozen --no-dev

# ── Runner ────────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS runner

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 1001 python \
    && useradd --system --uid 1001 --gid python eduvia

WORKDIR /app

COPY --from=builder --chown=eduvia:python /app/.venv /app/.venv
COPY --from=builder --chown=eduvia:python /app/src /app/src
COPY --from=builder --chown=eduvia:python /app/config /app/config
COPY --from=builder --chown=eduvia:python /app/pyproject.toml /app/pyproject.toml

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1 \
    APP_PORT=8000

USER eduvia

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=15s \
  CMD curl -fsS http://localhost:8000/v1/health || exit 1

CMD ["uvicorn", "eduvia_ai.main:app", "--host", "0.0.0.0", "--port", "8000"]
