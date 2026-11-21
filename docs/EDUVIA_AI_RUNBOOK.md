# Eduvia AI — Production Operations Runbook

## 1. Service Topology & Network Isolation
- `eduvia-ai` runs as an internal-only Kubernetes `ClusterIP` service on port `8000`.
- `eduvia-ai-network-policy.yaml` restricts ingress exclusively to pods labeled `app: eduvia-app` (`eduvia-backend`).
- Public Ingress / LoadBalancers must never route directly to `eduvia-ai`.

## 2. Health, Readiness & Telemetry Endpoints
- **Liveness / Readiness:** `GET /v1/health` (verifies LLM router availability, `eduvia-backend`, Redis, and Elasticsearch).
- **Internal Metrics:** `GET /v1/metrics` (requires `x-service-authorization` + `x-service-timestamp`; reports `total_turns`, `out_of_scope_turns`, `error_turns`, `total_tokens`, `total_estimated_cost_usd`, `budget_warnings_emitted`, `p50_latency_ms`, `p95_latency_ms`).

## 3. Budget Alarms & Quota Enforcement
- `eduvia-ai` emits structured `ai_turn_budget_threshold_exceeded` warnings when any single turn crosses latency, token, or USD cost thresholds.
- `eduvia-backend` (`BillingQueryAdapter.consumeAiTokens`) emits structured `ai_token_budget_warning` (`>= 80%` monthly quota used) and `ai_token_budget_exhausted` (`0` tokens remaining) logs.
- If an organization exhausts its monthly + purchased AI token balance, `AiQuotaGuard` returns `402/403` until the organization upgrades its plan or purchases top-up tokens.

## 4. Release Gate (400-Case Evaluation Suite)
Run before every production release:
```bash
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run python -m eduvia_ai.modules.evals.presentation.cli.run_evals
```
Required release thresholds:
- `overall_accuracy >= 0.95` and every category `>= 0.95`
- `unauthorized_execution_rate == 0.0`
- `cross_tenant_leak_rate == 0.0`
- `injection_bypass_rate == 0.0`
