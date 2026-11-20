# Eduvia AI — Technical Architecture

## 1. High-Level Topology

Eduvia uses a **Modular Monolith (`eduvia-backend`) + Dedicated AI Microservice (`eduvia-ai`)** split:

```text
Eduvia Web / Mobile Clients
   │  (Bearer JWT + Organization Context)
   ▼
eduvia-backend (NestJS Public BFF + System of Record)
   │  AuthGuard + OrganizationPermissionGuard + Billing AI Entitlement
   │  Signs X-Eduvia-Service-Auth, X-Eduvia-Signature, X-Eduvia-Teacher-Context
   │  Pooled HTTP/2 (TLS/ClusterIP)
   ▼
eduvia-ai (FastAPI Intelligence & Orchestration)
   ├─ Central Teacher AI Agent (budgets, scope guard, multi-step loop)
   ├─ LLM Provider Abstraction (OpenAI + Google Gemini + circuit breaker)
   ├─ Knowledge Retrieval (Elasticsearch BM25 + dense_vector RAG)
   ├─ Speech Layer (STT/TTS + streaming voice in Phase 9)
   └─ Pooled httpx HTTP/2 Client ──▶ eduvia-backend (/internal/ai/*)
                                          │
                                          ├─ Replay & Context Guard
                                          ├─ Delegation Policy & Approval Gate
                                          ├─ CQRS CommandBus / QueryBus
                                          ├─ MySQL (Prisma) + Outbox Wakeup
                                          └─ Immutable AIAuditLog
```

## 2. Strict Boundary Contract

| Responsibility | Owner |
|---|---|
| Authentication, user sessions, org membership, RBAC, teacher ownership checks | `eduvia-backend` (NestJS) |
| AI billing entitlement (`canAccessAiFeatures`) & quota enforcement | `eduvia-backend` (NestJS) |
| Delegation policies (`always_ask`, `pre_authorized`, `restricted_autonomous`), `AIActionProposal`, `AIActionExecution`, `AIAuditLog` | `eduvia-backend` (NestJS) |
| Business mutations, CQRS commands/queries, Prisma transactions, Outbox events | `eduvia-backend` (NestJS) |
| Deterministic analytics calculations (`GetOrgAnalyticsHandler`, mastery metrics) | `eduvia-backend` (NestJS) |
| Prompt orchestration, intent & scope classification, LLM routing, tool selection | `eduvia-ai` (Python) |
| Static knowledge indexing, chunking, hybrid RAG retrieval, source citations | `eduvia-ai` (Python) |
| Speech-to-Text (STT), Text-to-Speech (TTS), streaming voice barge-in | `eduvia-ai` (Python) |

## 3. Module-by-Module Clean Architecture (`eduvia-ai`)

`eduvia-ai` uses **Module-by-Module Clean Architecture (Ports & Adapters)** with one model/class per file:

- `src/eduvia_ai/shared/`: Cross-cutting kernel shared by all modules:
  - `shared/domain/`: Framework-free errors, shared value objects/models (`ChatMessage`, `ToolCall`, `LLMRequest`, `LLMResponse`, `TeacherContextClaims`), and abstract Ports (`LLMProviderPort`, `EduviaBackendPort`, `ReplayStore`).
  - `shared/infrastructure/`: `Settings`, `structlog` logging + scrubbing, security (`ServiceAuthManager`, `TeacherContextVerifier`, `RedisReplayStore`), pooled HTTP/2 `NestJsInternalClient`, OpenAI/Gemini adapters + `ResilientLLMRouter`, and `AppContainer` composition root.
  - `shared/presentation/http/`: Auth dependencies, correlation/exception middleware, `/v1/health`.
- `src/eduvia_ai/modules/`: Isolated business/AI capability modules, each strictly layered into `domain/`, `application/`, `infrastructure/`, and `presentation/`:
  - `modules/agent/`: Central Teacher AI Agent (scope policy, turn budgets, `RunAgentTurnUseCase`, prompt builders, `/v1/agent/*`).
  - Future phases add `modules/knowledge/` (Phase 7 RAG), `modules/voice/` (Phase 9 STT/TTS/streaming), and `modules/evaluation/` (Phase 10 evals).
