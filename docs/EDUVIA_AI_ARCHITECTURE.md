# Eduvia AI — Technical Architecture

## 1. High-Level Topology

Eduvia uses a **Modular Monolith (`eduvia-backend`) + Dedicated AI Microservice (`eduvia-ai`)** split:

```text
Eduvia Web / Mobile Clients
   │  (Bearer JWT + Organization Context)
   ▼
eduvia-backend (NestJS Public BFF + System of Record)
   │  AuthGuard + OrganizationPermissionGuard + Billing AI Entitlement
   │  Signs X-Eduvia-Service-Auth, X-Eduvia-Signature, X-Eduvia-Teacher-Context
   │  Pooled HTTP/2 (TLS/ClusterIP)
   ▼
eduvia-ai (FastAPI + LangGraph 1.2 + LangChain 1.5)
   ├─ LangGraph Teacher AI Agent (START -> prepare -> agent [LLM <-> Tools] -> finalize -> END)
   ├─ LangChain 1.5 Middleware Stack (Summarization, ModelFallback, ModelRetry,
   │    ModelCallLimit, ToolCallLimit, HumanInTheLoop, ToolGuard, ToolRetry, ToolError)
   ├─ Redis Checkpointer (AsyncRedisSaver — required across dev, test, staging, prod)
   ├─ Native LangChain Models (ChatGoogleGenerativeAI, ChatGroq, ChatOpenAI)
   ├─ Hybrid Knowledge RAG (Elasticsearch BM25 + dense_vector)
   ├─ Speech Layer (Groq/OpenAI STT, OpenAI TTS, Dictation, WebSocket streaming)
   ├─ Mathematics Engine (SymPy symbolic solver, graph analyzer, HMER recognizer)
   └─ Pooled httpx HTTP/2 Client ──▶ eduvia-backend (/internal/ai/*)
```

## 2. AI-Native Graph-First & Capability-Slice Layout

`eduvia-ai` avoids forced 4-layer Clean Architecture/DDD and organizes code around five AI engineering concerns:

- `src/eduvia_ai/agent/` — LangGraph `StateGraph`, Redis checkpointer, nodes (`prepare`, `llm`, `finalize`), LangChain 1.5 middleware stack (`summarization`, `model_routing`, `hitl`, `limits`, `tool_guard`), prompts, policies, streaming, and `AgentRunner`.
- `src/eduvia_ai/tools/` — Native LangChain `StructuredTool` factory for NestJS `/internal/ai/tools/catalog`, local RAG & Math tools, argument sanitizer, JSON schema validator, and outcome formatters.
- `src/eduvia_ai/models/` — Native LangChain `BaseChatModel` factory, `config/model_tiers.json` catalog, `ModelChoice` & fallback chain builders, and token pricing.
- `src/eduvia_ai/rag/`, `voice/`, `math/`, `evals/` — Self-contained capability slices.
- `src/eduvia_ai/api/`, `integrations/`, `core/` — Thin FastAPI routes (including `/v1/agent/turn/resume`), signed NestJS HTTP/2 client, JWT/HMAC auth, Redis replay store, config, metrics, and OpenTelemetry.
