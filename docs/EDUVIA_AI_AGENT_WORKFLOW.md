# Eduvia AI — Central Teacher Agent Workflow

## 1. Execution Flow (Per Turn)

1. **Authenticate Peer & Teacher Context:** Verify `X-Eduvia-Service-Auth`, HMAC signature, `jti` replay, and NestJS-minted `X-Eduvia-Teacher-Context`.
2. **Domain Scope & Safety Screening:** Reject non-Eduvia general-purpose requests (`OutOfScopeError` -> polite domain refusal) and prompt-injection attempts before allocating tool budgets.
3. **Context Hydration (`GET /internal/ai/context`):** Fetch teacher profile, org policy defaults, delegation modes, recent conversation turns, optional rolling summary, and pending action proposals in one batched HTTP/2 call.
4. **Tool Catalog Filtering (`GET /internal/ai/tools/catalog`):** Present only tools the teacher holds RBAC permissions and AI delegation access for.
5. **Bounded Agent Loop:**
   - Default budgets: `max_steps = 6`, `max_tool_calls = 10`, `max_duration_seconds = 25.0`, `max_tokens_per_turn = 12000`.
   - Read tools execute synchronously via `POST /internal/ai/tools/execute`.
   - Write tools check delegation policy:
     - `always_ask` (or high-risk): creates `AIActionProposal` via `POST /internal/ai/actions/propose`, returns `proposal_id` + `human_summary` so UI renders an approval confirmation card.
     - `pre_authorized` / `restricted_autonomous`: executes with a unique `Idempotency-Key` if within constraints.
6. **Turn Persistence & Rolling Summarization:** Persist redacted tool telemetry, assistant text, citations, and rolling conversation summary back to NestJS via `POST /internal/ai/conversations/:id/messages`.
