# ADR-003: Single Central Teacher AI Agent Initially

- **Status:** Accepted
- **Context:** Premature multi-agent hierarchies multiply latency, token usage, handoff errors, and prompt-injection surfaces.
- **Decision:** Deploy one Central Teacher AI Agent backed by a permission-filtered tool registry, explicit step/tool/token/duration budgets, and strict domain-scope refusal.
- **Consequences:** Deterministic debugging and clearer evaluation metrics; sub-agents can be extracted later only if benchmarks demonstrate need.
