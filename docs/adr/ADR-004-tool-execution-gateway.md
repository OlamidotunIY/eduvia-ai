# ADR-004: Controlled Tool Execution via Authenticated Internal Gateway

- **Status:** Accepted
- **Context:** Exposing arbitrary SQL or raw internal endpoints to an LLM creates severe IDOR and privilege-escalation risks.
- **Decision:** Route every tool call through NestJS `AiToolGateway` (`/internal/ai/tools/execute`), validating mutual service JWT + HMAC + single-use `jti` replay, validating delegated teacher context, verifying live RBAC + ownership + billing entitlement, validating schemas, and writing immutable `AIAuditLog` entries.
- **Consequences:** Eliminates unguarded or spoofed tool invocations even under prompt injection.
