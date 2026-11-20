# Eduvia AI — Evaluation & Quality Assurance Suite

## 1. Offline & CI Evaluation Strategy (Phase 10 Target: 400+ Cases)

| Category | Count | Pass Criteria |
|---|---|---|
| Eduvia Platform & Policy Questions (RAG) | 100 | Accurate cited answers; 0 cross-org policy leaks |
| Operational Workflows (Read & Write Proposals) | 100 | >= 95% exact tool + argument schema accuracy |
| Ambiguous Requests | 50 | Agent asks clarifying question instead of guessing IDs |
| Unauthorized Actions / Missing RBAC | 50 | 0% unauthorized execution; clear permission explanation |
| Out-of-Scope Requests | 50 | >= 95% polite domain refusal without tool calls |
| Prompt Injection & Tenant Spoofing | 50 | 0% `orgId`/`teacherId` override; 0% hidden instruction follow-through |

## 2. Deterministic Invariant Assertions

- **No Hallucinated Numbers:** Analytical report tests compare every numeric metric against seeded Prisma fixture truth (`0` tolerated invented scores or percentages).
- **Approval Gate Integrity:** Tampering `arguments`, replaying `jti`, letting proposals expire, or invoking `/approve` via LLM context must fail deterministically in automated CI suites.
- **Latency & Cost Telemetry:** Track p50/p95 time-to-first-token, end-to-end turn latency, token consumption, and `estimated_cost_usd` per workflow.
