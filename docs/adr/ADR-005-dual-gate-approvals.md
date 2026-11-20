# ADR-005: Dual-Gate Authorization, Delegation Policies & Approvals

- **Status:** Accepted
- **Context:** Having permission to perform an Eduvia action does not automatically mean a teacher wants AI executing mutations autonomously.
- **Decision:** Require both Eduvia RBAC authority and an `AIDelegationPolicy` allowance. State-changing tools default to `always_ask`, creating an `AIActionProposal` with canonical SHA-256 `argumentsHash` and 15-minute expiry. Execution happens only after an authenticated teacher confirms via `/approve`.
- **Consequences:** Prevents silent destructive writes and argument-tampering attacks.
