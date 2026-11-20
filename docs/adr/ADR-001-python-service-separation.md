# ADR-001: Dedicated Python (`eduvia-ai`) Service Separated from NestJS

- **Status:** Accepted
- **Context:** `eduvia-backend` is a TypeScript/NestJS DDD modular monolith. LLM orchestration, RAG chunking/reranking, evaluation suites, and speech pipelines have stronger, faster-moving libraries in Python.
- **Decision:** Run `eduvia-ai` (Python 3.12 + FastAPI) as a dedicated internal ClusterIP microservice alongside `eduvia-backend`. Communicate via pooled HTTP/2 + JSON with mutual JWT/HMAC authentication.
- **Consequences:** Independent scaling and deployment for AI/voice workloads without bloating NestJS, balanced by maintaining versioned `/internal/ai/*` and `/v1/*` contracts.
