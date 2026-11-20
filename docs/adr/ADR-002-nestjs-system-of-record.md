# ADR-002: NestJS (`eduvia-backend`) Remains Exclusive System of Record

- **Status:** Accepted
- **Context:** Duplicating Eduvia domain invariants (classroom capacity, teacher availability conflicts, RBAC permissions, teacher-to-parent messaging bans, transactional outbox events) in Python risks drift and security bypasses.
- **Decision:** `eduvia-ai` has zero direct MySQL/Prisma access. All business reads and writes execute through NestJS `/internal/ai/*`, dispatching existing CQRS handlers and transactional outbox persistence.
- **Consequences:** Single source of truth for all educational data, invariants, and domain events.
