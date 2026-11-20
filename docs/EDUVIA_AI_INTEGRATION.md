# Eduvia AI — NestJS ↔ Python Integration Protocol

## 1. Transport Choice

Service-to-service communication uses **pooled HTTP/2 + JSON** (`httpx.AsyncClient(http2=True)` on Python; keep-alive HTTP/2 client on NestJS) over an internal Kubernetes `ClusterIP` service (`http://eduvia-ai:8000` and `http://eduvia-app:3000`). Interactive UI streaming uses SSE (`text/event-stream`), and Phase 9b real-time audio uses WebSockets.

## 2. Signing & Canonical Request Format

Every internal HTTP call between `eduvia-backend` and `eduvia-ai` carries:

| Header | Purpose |
|---|---|
| `X-Eduvia-Service-Auth` | Short-lived HS256 JWT (`iss`, `aud`, `jti`, `iat`, `exp`, 60s TTL) |
| `X-Eduvia-Timestamp` | Unix epoch seconds string (`±30s` allowed skew) |
| `X-Eduvia-Signature` | Lowercase hex `HMAC-SHA256(secret, "{ts}.{METHOD}.{path_with_query}.{sha256_hex(body)}")` |
| `X-Eduvia-Teacher-Context` | Short-lived NestJS-minted HS256 JWT containing `{ teacher_id, org_id, conversation_id, session_id, correlation_id, permissions_snapshot, billing_tier }` |
| `X-Correlation-Id` | End-to-end distributed trace ID |
| `Idempotency-Key` | Required on all write, proposal, or message-append requests |

Body bytes use canonical JSON formatting (`separators=(",", ":")`, sorted keys, UTF-8) before computing both the SHA-256 body digest and sending over the wire.

## 3. NestJS Public BFF Routes (Exposed to Frontend)

Base prefix: `/organizations/:organizationId/ai/*` (enforces `AuthGuard`, `OrganizationPermissionGuard` with `ai:assistant:use` / `ai:delegation:manage`, and org billing check).

- `POST /conversations` / `GET /conversations` / `GET /conversations/:id`
- `POST /conversations/:id/messages` -> proxies to Python `POST /v1/agent/turn`
- `POST /conversations/:id/voice` -> proxies to Python `POST /v1/voice/turn` (Phase 9a)
- `POST /actions/:proposalId/approve` & `POST /actions/:proposalId/reject` (teacher-only; never callable by LLM)
- `GET /delegation-policies` & `PUT /delegation-policies/:category`

## 4. NestJS Internal AI Gateway Routes (`/internal/ai/*` — Cluster-Only)

Explicitly blocked at public ingress; validates both service JWT/HMAC replay and delegated teacher token:

- `GET /internal/ai/context` — Batch preload (teacher profile, active org, policies, workspace summary, preferences, recent turns, pending proposals).
- `GET /internal/ai/tools/catalog` — Permission- and policy-filtered JSON schemas for authorized tools.
- `POST /internal/ai/tools/execute` — Authoritative CQRS read or pre-authorized/approved write execution + `AIAuditLog`.
- `POST /internal/ai/actions/propose` — Creates pending `AIActionProposal` with canonical `argumentsHash` and 15-minute TTL.
- `GET /internal/ai/actions/:id` — Scoped status lookup.
- `POST /internal/ai/conversations/:id/messages` — Persists assistant message, redacted tool metadata, and conversation summary.

## 5. Python Internal API (`/v1/*` — Cluster-Only)

- `GET /v1/health` — Readiness & liveness probe.
- `POST /v1/agent/turn` — Synchronous single-turn agent execution.
- `POST /v1/agent/turn/stream` — SSE streaming turn (Phase 3+).
- `POST /v1/voice/turn` — STT -> Agent -> TTS audio turn (Phase 9a).
- `POST /v1/knowledge/ingest` & `DELETE /v1/knowledge/:id` — Knowledge indexing lifecycle (Phase 7).
