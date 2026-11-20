# ADR-007: Defense-in-Depth Tenant & Teacher Isolation

- **Status:** Accepted
- **Context:** Student academic records and multi-org workspaces require strict tenant and teacher-level isolation.
- **Decision:** `orgId` and `teacherId` originate strictly from the NestJS user session, travel inside a signed `X-Eduvia-Teacher-Context` token, are ignored/stripped from LLM tool arguments, and are enforced at NestJS guards, CQRS handlers, Elasticsearch filters, and AI conversation queries.
- **Consequences:** Structural protection against cross-tenant data leakage via prompt injection or IDOR.
