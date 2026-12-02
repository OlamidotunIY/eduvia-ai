# Eduvia AI — LangGraph Agent Workflow

## 1. Graph Topology

Every turn executes on the same compiled LangGraph `StateGraph` backed by `AsyncRedisSaver`:

1. **`prepare` node:** Validates teacher conversation ownership, runs `ScopeGuard` + `IntentRouter` (blocking prompt injection / out-of-scope prompts and fast-pathing trivial greetings), and concurrently loads NestJS workspace context and Elasticsearch RAG passages.
2. **`agent` node (`create_agent` ReAct loop):** Executes the `LLM ⇄ Tools` loop with native LangChain 1.5 middleware:
   - `SummarizationMiddleware` compresses older turns when token thresholds are exceeded.
   - `ModelRetryMiddleware` + `ModelFallbackMiddleware` cascade across configured providers (`gemini`, `groq`, `openai`) within the org's `max_allowed_tier`.
   - `ModelCallLimitMiddleware` + `ToolCallLimitMiddleware` enforce step and tool budgets.
   - `HumanInTheLoopMiddleware` pauses execution with LangGraph `interrupt()` whenever the LLM invokes a write tool.
   - `ToolGuardMiddleware` + `ToolRetryMiddleware` + `ToolErrorMiddleware` strip forbidden identity keys, validate JSON schemas, suppress duplicate reads, and convert errors to structured `ToolMessage`s.
3. **`finalize` node:** Records total latency and final turn status before reaching `END`.

## 2. Pure Pause & Resume Human-in-the-Loop (HITL)

1. When the LLM invokes a write tool, `HumanInTheLoopMiddleware` calls LangGraph `interrupt()`, persisting the exact checkpoint in Redis (`thread_id = {org_id}:{conversation_id}`).
2. `eduvia-ai` returns `interrupted: true` with `interrupts` (or emits an SSE `interrupt` event) to `eduvia-backend`.
3. Once the teacher approves, edits arguments, or rejects in the UI, `eduvia-backend` calls `POST /v1/agent/turn/resume` (or `/v1/agent/turn/resume/stream`), which resumes the paused checkpoint via `Command(resume=...)`.
