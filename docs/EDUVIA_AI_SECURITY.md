# Eduvia AI — Security Architecture

## 1. Threat Model & Trust Boundaries

1. **Public Internet -> NestJS (`eduvia-backend`):** Untrusted; protected by Firebase/Eduvia Bearer JWT, Redis session revocation checks, organization membership/RBAC (`OrganizationPermissionGuard`), validation pipes, and rate limiting.
2. **NestJS <-> `eduvia-ai`:** Internal service boundary; neither service trusts network locality alone. Protected by mutual JWT (`X-Eduvia-Service-Auth`), HMAC-SHA256 body/path/timestamp signatures, ±30s clock skew check, and single-use `jti` replay protection in Redis (`SET NX EX`).
3. **LLM / RAG Output -> Tool Execution:** Treated as **untrusted input**. Prompt injections inside user prompts or retrieved documents cannot escalate privileges, override `teacherId`/`orgId`, or bypass approvals.

## 2. Identity Integrity (Zero Client/LLM Spoofing)

- `teacherId`, `orgId`, and `conversationId` are derived exclusively from the verified user session on NestJS and sealed into `X-Eduvia-Teacher-Context`.
- Tool schemas strip or ignore client/LLM-supplied `orgId`/`teacherId` when executing against NestJS CQRS handlers.
- NestJS `/internal/ai/*` re-validates live organization membership, RBAC permissions, teacher resource ownership (`primaryTeacherId` / `teacherId`), and org billing AI entitlements (`canAccessAiFeatures`) on every tool execution.

## 3. Dual-Gate Authorization & Approvals

An AI write operation succeeds only when **both** gates pass:
1. **User Authority:** The authenticated teacher holds the underlying Eduvia permission (e.g., `classrooms:update`, `lessons:manage`, `reports:submit`) and owns/is authorized for the target resource.
2. **Delegation Policy:** The teacher's `AIDelegationPolicy` allows it:
   - `always_ask` (default for writes): creates `AIActionProposal` (`pending_approval`, canonical `argumentsHash = sha256(canonical_json(arguments))`, 15-minute TTL). Execution happens only after the teacher explicitly hits `/approve` via an authenticated client session.
   - `pre_authorized` / `restricted_autonomous`: allowed only for explicitly permitted low/medium-risk operations matching JSON constraints.
   - High-risk/irreversible operations (e.g., `close_classroom`, `delete_classroom`, `remove_student`, `submit_lesson_report`) always require explicit teacher approval.

## 4. Secret & Log Hygiene

- Production startup fails fast (`Settings.validate_production_safety`) if `ALLOW_MOCK_LLM=true`, if any service secret is weak/default, or if no real LLM key is configured.
- `structlog` automatically redacts tokens, secrets, passwords, signatures, and auth headers from all structured logs.
- `eduvia-ai` never has MySQL credentials or network access to Prisma database tables directly.
