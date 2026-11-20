# Eduvia AI (`eduvia-ai`)

Dedicated Python + FastAPI AI Intelligence & Agent Orchestration microservice for **Eduvia**.

`eduvia-ai` acts strictly as the **cognitive and orchestration layer** for Eduvia's Teacher AI Assistant (LLM orchestration, intent classification, domain scoping, tool orchestration, RAG over static knowledge, voice pipelines, and offline evaluation). **`eduvia-backend` (NestJS) remains the sole authoritative system of record** for authentication, RBAC, billing entitlements, delegation policies, approvals, domain invariants, and MySQL persistence.

## Local Setup

Requires **Python 3.12+** and **`uv`**.

```powershell
# Install dependencies
uv sync

# Copy environment configuration
Copy-Item .env.example .env

# Run unit tests
uv run pytest

# Lint & static type check
uv run ruff check src tests
uv run mypy src

# Start FastAPI dev server
uv run uvicorn eduvia_ai.main:app --reload --port 8000
```

## Architecture Documentation

See [`docs/`](./docs/) for full engineering specs and Architecture Decision Records (`ADR-001` through `ADR-007`).
