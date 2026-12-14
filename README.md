# Eduvia AI — Agent Orchestration & Intelligence Service

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-v1.2-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![LangChain](https://img.shields.io/badge/LangChain-v1.5-1C3C3C)](https://www.langchain.com/)
[![Redis](https://img.shields.io/badge/Checkpointer%20%26%20Replay-Redis%20v8-DC382D?logo=redis&logoColor=white)](https://redis.io/)
[![Elasticsearch](https://img.shields.io/badge/Hybrid%20RAG-Elasticsearch%208.x-005571?logo=elasticsearch&logoColor=white)](https://www.elastic.co/)
[![SymPy](https://img.shields.io/badge/Math%20Engine-SymPy-3B5526)](https://www.sympy.org/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)](https://docs.astral.sh/uv/)

> **Eduvia AI (`eduvia-ai`)** is the dedicated Python cognitive, agent orchestration, multimodal STEM/math, hybrid RAG, and voice intelligence microservice for **Eduvia**. While `eduvia-backend` (NestJS) remains the sole authoritative system of record for authentication, RBAC, billing entitlements, domain invariants, and persistence, `eduvia-ai` powers multi-step LangGraph teacher workflows, human-in-the-loop (HITL) approvals, tiered multi-provider model routing, handwritten math recognition and symbolic solving, voice dictation/streaming, and organization-isolated knowledge retrieval.

---

## Table of Contents

- [1. Executive Overview](#1-executive-overview)
- [2. System Architecture](#2-system-architecture)
  - [2.1 Architectural Pillars & ADRs](#21-architectural-pillars--adrs)
  - [2.2 Architecture Diagram](#22-architecture-diagram)
  - [2.3 Turn Execution & HITL Sequence](#23-turn-execution--hitl-sequence)
- [3. Core Subsystems](#3-core-subsystems)
  - [Subsystem 01: LangGraph Agent & Middleware Stack](#subsystem-01-langgraph-agent--middleware-stack)
  - [Subsystem 02: Dynamic Tiered Model Routing & Fallbacks](#subsystem-02-dynamic-tiered-model-routing--fallbacks)
  - [Subsystem 03: Tool Gateway, Sanitization & Lean Projections](#subsystem-03-tool-gateway-sanitization--lean-projections)
  - [Subsystem 04: Mathematics Vision, SymPy Solver & Graph Analyzer](#subsystem-04-mathematics-vision-sympy-solver--graph-analyzer)
  - [Subsystem 05: Hybrid RAG Knowledge Pipeline](#subsystem-05-hybrid-rag-knowledge-pipeline)
  - [Subsystem 06: Voice Turn, WebSocket Streaming & Dictation](#subsystem-06-voice-turn-websocket-streaming--dictation)
  - [Subsystem 07: Security, Service Auth & Tenant Isolation](#subsystem-07-security-service-auth--tenant-isolation)
  - [Subsystem 08: Offline Evaluation Suite](#subsystem-08-offline-evaluation-suite)
- [4. HTTP & WebSocket API Surface](#4-http--websocket-api-surface)
- [5. Authorized Tooling Model](#5-authorized-tooling-model)
- [6. Project Layout](#6-project-layout)
- [7. Getting Started](#7-getting-started)
  - [7.1 Prerequisites](#71-prerequisites)
  - [7.2 Installation](#72-installation)
  - [7.3 Environment Variables](#73-environment-variables)
  - [7.4 Running the Service](#74-running-the-application)
- [8. Testing, Linting & Evals](#8-testing-linting--evals)
- [9. Deployment, Observability & Operations](#9-deployment-observability--operations)

---

## 1. Executive Overview

`eduvia-ai` runs as an internal ClusterIP / private-network microservice paired with `eduvia-backend`. It receives requests over mutual JWT + HMAC-SHA256 authenticated channels carrying a short-lived delegated **Teacher Context Token** (`X-Eduvia-Teacher-Context`) minted by NestJS.

### Core Responsibilities

| Area | Responsibility |
| :--- | :--- |
| **Teacher AI Orchestrator** | Multi-turn LangGraph `StateGraph` (`prepare` → `agent` → `finalize`) with Redis checkpoint persistence (`thread_id = {org_id}:{conversation_id}`), SSE streaming, and resumable HITL interrupts. |
| **Tiered Model Routing** | Effort-aware (`low`, `medium`, `high`, `auto`) and entitlement-capped multi-provider routing across Gemini, Groq, and OpenAI loaded dynamically from `config/model_tiers.json`. |
| **Authorized Backend Tools** | Dynamically builds LangChain tools from `eduvia-backend`'s `/internal/ai/tools/catalog`, enforcing schema validation, tenant argument stripping, and configurable read/write human approval. |
| **Board Mathematics & HMER** | Vision-backed handwritten ink classification (`/v1/math/recognize`), deterministic SymPy step-by-step solving (`/v1/math/solve`), and curve analysis (`/v1/math/analyze-graph`). |
| **Hybrid RAG Knowledge Base** | Organization-isolated & global markdown chunking, dense/BM25 hybrid search on Elasticsearch 8.x, and prompt-injection Context isolation. |
| **Voice & Live Dictation** | Groq Whisper STT (`whisper-large-v3-turbo`), OpenAI TTS (`tts-1`), hallucination filtering, stateful incremental dictation (`/v1/voice/dictate`), and WebSocket barge-in streaming (`/v1/voice/stream`). |

---

## 2. System Architecture

### 2.1 Architectural Pillars & ADRs

Architecture Decision Records live under [`docs/adr/`](./docs/adr/):

1. **`ADR-001` Python Service Separation**: Runs LLM orchestration, math, RAG, and voice pipelines in Python 3.12 + FastAPI alongside `eduvia-backend` over pooled HTTP/2.
2. **`ADR-002` NestJS System of Record**: `eduvia-backend` exclusively owns identity, RBAC permissions, MySQL state, billing/quota enforcement, and business invariants.
3. **`ADR-003` Central Teacher Agent**: One coherent LangGraph agent (`prepare` → `agent` loop → `finalize`) handles workspace ops, lesson planning, progress queries, and guidance without brittle multi-agent handoff loops.
4. **`ADR-004` Tool Execution Gateway**: Zero direct DB/SQL access from `eduvia-ai`; all workspace reads/writes proxy back through signed `/internal/ai/tools/execute` calls on NestJS.
5. **`ADR-005` Dual-Gate HITL Approvals**: LangChain `HumanInTheLoopMiddleware` pauses mutations with editable arguments (`approve`, `edit`, `reject`) paired with server-side proposal state on NestJS, honoring org/teacher policy overrides (`requires_approval` / `always_require_approval`).
6. **`ADR-006` Elasticsearch RAG vs Live Tools**: Static documentation, policies, and academy handbooks live in hybrid Elasticsearch RAG, whereas live workspace state (classrooms, lessons, mastery) uses structured backend CQRS read tools.
7. **`ADR-007` Strict Tenant Isolation**: Org scope (`org_id`, `teacher_id`) is derived strictly from the signed `X-Eduvia-Teacher-Context` token; `ArgumentSanitizer` strips forged `orgId`/`organizationId`/`teacherId`/`userId` fields from LLM tool arguments.

### 2.2 Architecture Diagram

```mermaid
flowchart TD
    Backend["eduvia-backend (NestJS)\nJWT + HMAC + Delegated Teacher Context"]

    subgraph API ["FastAPI Edge (/v1)"]
        AgentRoutes["/v1/agent/turn & /stream & /resume"]
        MathRoutes["/v1/math/recognize, /solve, /analyze-graph"]
        KnowledgeRoutes["/v1/knowledge/ingest, /search, DELETE"]
        VoiceRoutes["/v1/voice/turn, /dictate, WS /stream"]
        HealthMetrics["/v1/health, /v1/metrics, /metrics"]
    end

    subgraph AgentCore ["LangGraph Orchestrator"]
        Prepare["prepare_node\nIntentRouter, ScopeGuard, Context & RAG"]
        AgentLoop["agent_loop_node\nMiddleware Stack + Model Router + Tools"]
        Finalize["finalize_node\nCitations, Usage & Summary"]
        Checkpointer["AsyncRedisSaver\n(org_id:conversation_id)"]
    end

    subgraph Engines ["Domain Engines"]
        SymPy["Math & HMER Engine\nVision + SymPy + GraphAnalyzer"]
        RAG["Hybrid RAG Service\nMarkdown Chunker + ES 8.x + InjectionGuard"]
        Voice["Voice Pipeline\nGroq Whisper STT + Refiner + OpenAI TTS"]
    end

    subgraph Providers ["External LLM & Data"]
        LLMs["Gemini / Groq / OpenAI\n(config/model_tiers.json)"]
        ES["Elasticsearch 8.x"]
        Redis["Redis\n(Checkpoints + JTI Replay Guard)"]
    end

    Backend -->|"HTTP/2 Signed"| API
    AgentRoutes --> Prepare --> AgentLoop --> Finalize
    AgentLoop <-->|"Thread State"| Checkpointer
    Checkpointer <--> Redis
    AgentLoop -->|"LLM Calls"| LLMs
    AgentLoop -->|"Signed Tool Calls (/internal/ai/tools/execute)"| Backend
    AgentLoop -->|"Local Tools"| SymPy
    AgentLoop -->|"search_knowledge_base"| RAG

    MathRoutes --> SymPy
    KnowledgeRoutes --> RAG --> ES
    VoiceRoutes --> Voice --> AgentRoutes
```

### 2.3 Turn Execution & HITL Sequence

```mermaid
sequenceDiagram
    participant NestJS as eduvia-backend
    participant FastAPI as eduvia-ai (/v1/agent)
    participant Guard as ScopeGuard & IntentRouter
    participant Graph as LangGraph Agent + Middleware
    participant LLM as Model Tier Router (Gemini/Groq/OpenAI)
    participant Tools as NestJS Tool Gateway

    NestJS->>FastAPI: POST /v1/agent/turn/stream (JWT + HMAC + X-Eduvia-Teacher-Context)
    FastAPI->>Guard: Pre-flight prompt-injection & scope classification
    alt Out of scope or trivial greeting
        Guard-->>FastAPI: Fast-path immediate reply (0 tool calls)
    else Eduvia workspace / help request
        FastAPI->>Graph: Invoke StateGraph with Redis thread checkpoint
        Graph->>LLM: Dispatch with effort/tier routing & prior-turn compaction
        LLM-->>Graph: Read tool call(s)
        Graph->>Tools: POST /internal/ai/tools/execute (sanitized args)
        Tools-->>Graph: Lean DB projection JSON
        LLM-->>Graph: Write tool call(s)
        alt Tool requires HITL approval
            Graph-->>FastAPI: LangGraph __interrupt__ (action_requests)
            FastAPI-->>NestJS: SSE interrupt event + usage summary
            NestJS->>FastAPI: POST /v1/agent/turn/resume/stream (approve / edit / reject)
            FastAPI->>Graph: Resume Command(resume=HITLResponse)
            Graph->>Tools: Execute approved/edited mutation
            Tools-->>Graph: Mutation confirmation
        end
        Graph-->>FastAPI: Final assistant response + citations + TokenUsage
        FastAPI-->>NestJS: SSE delta / tool / done events
    end
```

---

## 3. Core Subsystems

### Subsystem 01: LangGraph Agent & Middleware Stack
- **Location**: `src/eduvia_ai/agent/`
- **Graph Topology** (`graph.py`): 3-node `StateGraph` (`prepare` → `agent` → `finalize`) backed by `AsyncRedisSaver` (`checkpointer.py`) with configurable TTL (`redis_checkpoint_ttl_minutes`).
- **Pre-Flight Policies** (`policies/`):
  - `ScopeGuard`: Blocks prompt-injection probes, system-prompt leaks, RBAC-bypass attempts, and off-topic requests (crypto, exploit payloads, unrelated content).
  - `IntentRouter`: Fast-paths trivial greetings and pure help queries without invoking external tool loops.
- **Ordered Middleware Stack** (`middleware/stack.py`):
  1. `ResilientSummarizationMiddleware` (`summarization.py`): Automatically compresses long histories above `AGENT_SUMMARY_TRIGGER_TOKENS` while gracefully catching transient summarization errors without failing the turn.
  2. `ModelRetryMiddleware` & `ModelFallbackMiddleware` (`model_routing.py`): Retries transient errors with exponential backoff + jitter and cascades cleanly across backup providers/models.
  3. `ModelCallLimitMiddleware` & `ToolCallLimitMiddleware` (`limits.py`): Enforces `AGENT_MAX_STEPS` and `AGENT_MAX_TOOL_CALLS` safety bounds.
  4. `HumanInTheLoopMiddleware` (`hitl.py`): Batched interrupts (`approve`, `edit`, `reject`) governed by `effective_requires_approval(spec)` (`always_require_approval`, explicit org/teacher catalog overrides via `spec.requires_approval`, defaulting `write` tools to `True` and `read` tools to `False`).
  5. `ToolGuardMiddleware` (`tool_guard.py`): Strips forbidden tenant override keys, validates arguments against dynamic tool JSON Schemas, and breaks duplicate read loops (`duplicate_skipped`).
- **Streaming & History Hygiene** (`streaming.py`, `nodes/llm_node.py`, `runner.py`):
  - Streams structured Server-Sent Events (`status`, `delta`, `tool`, `interrupt`, `done`, `error`).
  - `_compact_prior_turn_messages` strips empty prior `AIMessage` stubs and compacts large historical `ToolMessage` payloads to prevent context bloat across multi-turn conversations.

### Subsystem 02: Dynamic Tiered Model Routing & Fallbacks
- **Location**: `src/eduvia_ai/models/`, `config/model_tiers.json`
- **Effort & Entitlement Mapping**:
  - Teachers select effort (`low`, `medium`, `high`, or `auto`), bounded by the organization's `max_allowed_tier` plan entitlement.
  - `low`: Strictly routes across **all enabled free models** (currently Gemini `gemini-3.8-flash` and Groq models enabled in `config/model_tiers.json`; 8k-TPM models like `openai/gpt-oss-20b` are disabled to avoid 413 mid-session failures). If one free model fails mid-session, `ModelFallbackMiddleware` seamlessly fails over across the remaining free options.
  - `medium`: Routes across `gemini-4-hydrogen`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `gemini-3.8-flash`, and `gpt-5-mini`.
  - `high`: Routes across `gemini-4-carbon`, `gemini-4-neon`, `gpt-6.2-sol`, and `gpt-6.2-astra` (requires `ALLOW_PAID_MODELS=true` when enabled for paid billing tiers).
  - `auto`: Classifies prompt word count and complexity markers (`diagnostic`, `root cause`, `remediation`, `curriculum`, `bulk`, `update`, etc.) into `low`, `medium`, or `high` dynamically via `_resolve_effort_tier`.
- **Usage & Cost Accounting** (`pricing.py`): Tracks cumulative `input_tokens`, `output_tokens`, `reasoning_tokens`, `total_tokens`, active model `context_limit`, and USD cost estimates across every LLM step in multi-step tool turns.

### Subsystem 03: Tool Gateway, Sanitization & Lean Projections
- **Location**: `src/eduvia_ai/tools/`, `src/eduvia_ai/integrations/nestjs_client.py`
- **Backend Tool Factory** (`backend_factory.py`): Converts catalog entries returned by `eduvia-backend` `GET /internal/ai/tools/catalog` into typed Pydantic-validated `StructuredTool` instances executed over `POST /internal/ai/tools/execute` with deterministic idempotency keys.
- **Native Local Tools** (`tools/local/`):
  - `search_knowledge_base`: Queries Eduvia's hybrid Elasticsearch/in-memory RAG store with org-scoped filters.
  - `solve_board_math` & `plot_board_graph`: Deterministic symbolic solving and graph point/derivative analysis exposed directly to the agent when planning lessons or problems.
- **Safety & Formatting**:
  - `ArgumentSanitizer`: Removes LLM-supplied tenant keys (`orgId`, `organizationId`, `teacherId`, `userId`) before arguments leave the sandbox.
  - `ToolArgumentValidator` & `formatter.py`: Validates JSON Schema types cleanly and formats valid-JSON compact tool summaries & UI navigation/artifact actions (`build_ui_action`).

### Subsystem 04: Mathematics Vision, SymPy Solver & Graph Analyzer
- **Location**: `src/eduvia_ai/math/`
- **Handwritten Math & Ink Classification (`stroke_recognizer.py`)**:
  - Inspects whiteboard selection images (`image_base64`) or stroke data via vision-capable models strictly within low-cost/free tiers (`Groq` Qwen/Vision -> `low`/`free medium` tiers).
  - Outputs structured `HmerRecognitionResult`: `category` (`math`, `chemistry`, `physics`, `english`, `diagram`, `unknown`), clean ASCII/SymPy `expression`, `can_plot_graph`, `suggested_operations`, and `confidence`.
  - Supports deterministic algebraic classification fallback when `hint_text` is provided.
- **Symbolic Math Solver (`sympy_engine.py`)**:
  - Safely parses validated expressions with implicit multiplication and caret (`^`) exponentiation.
  - Executes `solve`, `simplify`, `factor`, `expand`, `differentiate`, `integrate`, and descriptive `stats` (mean, median, population variance/std dev), returning step-by-step LaTeX derivations (`MathStep`) or answer-only output.
- **Interactive Graph Analyzer (`graph_analyzer.py`)**:
  - Computes real `x`-intercepts, `y`-intercept, stationary vertices, quadratic axis of symmetry, symbolic first derivative (`derivative_latex`), and optional tangent line equation at `tangent_at_x` alongside normalized viewport bounds.

### Subsystem 05: Hybrid RAG Knowledge Pipeline
- **Location**: `src/eduvia_ai/rag/`
- **Ingestion & Chunking** (`chunker.py`, `service.py`, `store.py`):
  - Chunks Markdown knowledge documents cleanly, computes SHA-256 content hashes, embeds chunks, and atomically replaces prior chunks per `document_id` and scope (`global` vs `organization`).
- **Tenant-Safe Hybrid Retrieval**:
  - Combines vector similarity + keyword search on Elasticsearch 8.x (with automatic in-memory fallback if ES is unavailable locally).
  - Wraps retrieved passages through `KnowledgeInjectionGuard` (`injection_filter.py`) so untrusted document text cannot hijack agent instructions.
  - Auto-seeds baseline Eduvia platform guides at startup (`seed.py`).

### Subsystem 06: Voice Turn, WebSocket Streaming & Dictation
- **Location**: `src/eduvia_ai/voice/`
- **Providers**:
  - **STT** (`stt.py`): Groq Whisper (`whisper-large-v3-turbo`, `verbose_json`) with confidence/no-speech segment filtering.
  - **TTS** (`tts.py`): OpenAI Speech (`tts-1`, MP3 output across supported voice presets).
- **Flows**:
  - **Voice Turn (`POST /v1/voice/turn`)**: Validates audio MIME/size (`validator.py`) → transcribes speech → runs `AgentRunner.run_turn(input_mode="voice")` → optionally synthesizes spoken response audio (`audio_base64`).
  - **Incremental Dictation (`POST /v1/voice/dictate`)**: Accumulates session audio chunks with TTL eviction, strips common Whisper silence hallucinations (`thank you`, `thanks for watching`, etc.), and optionally refines raw segments (`refiner.py`).
  - **Real-Time WebSocket (`WS /v1/voice/stream`)**: Stateful streaming gateway supporting `audio_chunk`, `commit`, and instant `barge_in` cancellation events (`stream_session.py`).

### Subsystem 07: Security, Service Auth & Tenant Isolation
- **Location**: `src/eduvia_ai/integrations/service_auth.py`, `replay_store.py`, `teacher_context.py`, `api/deps.py`
- **Mutual Service-to-Service Auth**:
  - Every `/v1/*` protected call from `eduvia-backend` (and outbound call to `/internal/ai/*`) is verified using short-lived HS256 service JWTs (`iss`, `aud`, `jti`, `exp`), HMAC-SHA256 request body signatures (`X-Service-Timestamp`, `X-Service-Signature` verified with `hmac.compare_digest`), timestamp skew windows (`AI_SIGNATURE_MAX_SKEW_SECONDS`), and Redis-backed `jti` replay protection (`AI_REPLAY_TTL_SECONDS`).
- **Production Safety Validator** (`core/config.py`): Prevents boot in `staging`/`production` if default secrets (< 32 chars), `ALLOW_MOCK_LLM=true`, or missing LLM provider keys are detected.

### Subsystem 08: Offline Evaluation Suite
- **Location**: `src/eduvia_ai/evals/`
- Provides dataset loaders, deterministic fake adapters (`fakes.py`), threshold scoring (`runner.py`), and a runnable CLI (`cli.py`) to validate routing, scope safety, and tool-use accuracy offline with Redis checkpointing before releases.

---

## 4. HTTP & WebSocket API Surface

All application endpoints are mounted under `/v1` (with `/metrics` exposed at root for Prometheus scraping):

| Endpoint | Method | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `/v1/health` | `GET` | Public | Dependency readiness check (`redis`, `llm` providers, `elasticsearch`). |
| `/v1/metrics` | `GET` | Service Auth | JSON runtime telemetry snapshot (turns, latency, tokens, cost, scope refusals). |
| `/metrics` | `GET` | Internal Scrape | Prometheus exposition format (`prometheus_client`). |
| `/v1/agent/turn` | `POST` | Service + Teacher Context | Synchronous teacher assistant turn returning final reply, tool summary, citations, interrupts, and token usage. |
| `/v1/agent/turn/stream` | `POST` | Service + Teacher Context | SSE stream emitting real-time `status`, `delta`, `tool`, `interrupt`, and `done` events. |
| `/v1/agent/turn/resume` | `POST` | Service + Teacher Context | Resumes a paused HITL interrupt with `approve`, `edit` (modified args), or `reject` decision. |
| `/v1/agent/turn/resume/stream` | `POST` | Service + Teacher Context | Streaming HITL resume over SSE. |
| `/v1/math/recognize` | `POST` | Service Auth | Classifies handwritten board selections (`image_base64` / `strokes` / `hint_text`) into clean expressions and plot metadata. |
| `/v1/math/solve` | `POST` | Service Auth | Symbolic SymPy solver (`solve`, `simplify`, `factor`, `expand`, `differentiate`, `integrate`, `stats`). |
| `/v1/math/analyze-graph` | `POST` | Service Auth | Extracts intercepts, vertices, axis of symmetry, derivative, and tangent lines for plotting. |
| `/v1/knowledge/ingest` | `POST` | Service Auth | Chunks, embeds, and indexes `global` or `organization` markdown documents into Elasticsearch/RAG. |
| `/v1/knowledge/{document_id}` | `DELETE` | Service Auth | Deletes indexed knowledge chunks for a document (scoped by `org_id`). |
| `/v1/knowledge/search` | `POST` | Service Auth | Hybrid semantic + lexical knowledge search returning ranked passages & formatted context. |
| `/v1/voice/turn` | `POST` | Service + Teacher Context | Audio upload → Groq Whisper STT → Teacher Agent turn → optional OpenAI TTS synthesis. |
| `/v1/voice/dictate` | `POST` | Service + Teacher Context | Stateful dictation chunk accumulator/refiner for voice-to-text composer UX. |
| `/v1/voice/stream` | `WS` | Teacher Context Token | Bidirectional streaming voice socket supporting `audio_chunk`, `commit`, and `barge_in`. |

---

## 5. Authorized Tooling Model

Workspace tools are never hardcoded to touch SQL tables directly. At runtime:
1. `eduvia-backend` serves only the caller's RBAC-permitted tool descriptors via `GET /internal/ai/tools/catalog`.
2. `backend_factory.py` constructs dynamic LangChain tools with runtime schema validation and HITL metadata (`requires_approval`, `always_require_approval`, `mode`).
3. `ToolGuardMiddleware` strips tenant keys (`orgId`, `teacherId`, etc.) and suppresses redundant identical read lookups within a turn.
4. Reads execute automatically through `POST /internal/ai/tools/execute` returning lean DB projections; writes trigger `HumanInTheLoopMiddleware` interrupts unless explicitly auto-approved in org/teacher catalog settings.

For the full workspace tool matrix (Classrooms, Lessons, Boards/Assignments, Reports/Mastery, Messaging, Search), see [`docs/EDUVIA_AI_TOOL_CATALOG.md`](./docs/EDUVIA_AI_TOOL_CATALOG.md).

---

## 6. Project Layout

```
eduvia-ai/
├── config/
│   └── model_tiers.json         # Declarative tiered model catalog (low/medium/high, free vs paid)
├── docs/
│   ├── adr/                     # Architecture Decision Records (ADR-001 through ADR-007)
│   └── EDUVIA_AI_*.md           # Architecture, workflow, tool catalog, RAG, voice, security, runbook docs
├── infrastructure/
│   ├── docker/                  # Local Docker Compose orchestration
│   └── k8s/                     # Kubernetes Deployment, HPA, NetworkPolicy & Kustomization
├── src/eduvia_ai/
│   ├── agent/                   # LangGraph StateGraph, Runner, SSE Streaming, Middleware, Policies & Prompts
│   ├── api/                     # FastAPI routers, Pydantic schemas, deps & correlation middleware
│   ├── core/                    # Settings, AppRuntime wiring, OTel, Prometheus metrics, structured logging
│   ├── evals/                   # Offline agent evaluation harness, datasets, fakes & CLI
│   ├── integrations/            # Pooled HTTP/2 NestJS internal client, JWT/HMAC auth, replay guard & TeacherContext
│   ├── math/                    # Vision HMER recognizer, SymPy symbolic solver & GraphAnalyzer
│   ├── models/                  # ModelCatalog, ModelFactory, Effort/Tier ModelChoices & token pricing
│   ├── rag/                     # Markdown chunker, embeddings, injection guard, ES/in-memory hybrid store
│   ├── tools/                   # Dynamic backend tool factory, sanitizer, schema validator & local math/RAG tools
│   ├── voice/                   # Groq Whisper STT, OpenAI TTS, dictate accumulator, refiner & WS barge-in session
│   └── main.py                  # FastAPI entrypoint & lifespan management
├── tests/                       # Async unit & integration test suites (pytest + respx)
├── .env.example                 # Template environment configuration
├── Dockerfile                   # Multi-stage Python 3.12 + uv production image
├── Makefile                     # Local Docker and AWS K3s build/deploy/log targets
└── pyproject.toml               # Dependencies, ruff, mypy (strict), and pytest configuration
```

---

## 7. Getting Started

### 7.1 Prerequisites

- **Python**: `3.12+`
- **`uv`**: Fast Python package & environment manager
- **Redis**: `v7+` / `v8+` (for LangGraph checkpointing and `jti` replay protection)
- *(Optional)* **Elasticsearch**: `v8.x` (falls back gracefully if unavailable locally)

### 7.2 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/OlamidotunIY/eduvia-ai.git
   cd eduvia-ai
   ```

2. **Install dependencies:**
   ```bash
   uv sync
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```

### 7.3 Environment Variables

| Variable | Description | Default / Example |
| :--- | :--- | :--- |
| `APP_ENV` | Runtime environment (`development`, `test`, `staging`, `production`) | `development` |
| `APP_PORT` | FastAPI HTTP/WebSocket listening port | `8000` |
| `EDUVIA_BACKEND_INTERNAL_URL` | Base URL for `eduvia-backend` internal APIs | `http://localhost:3000` |
| `EDUVIA_BACKEND_HTTP2` | Enable HTTP/2 connection pooling to NestJS | `true` |
| `AI_SERVICE_AUTH_SECRET` | Shared service-to-service HS256 JWT secret (min 32 chars in prod) | `change-me-...` |
| `AI_SERVICE_HMAC_SECRET` | Shared HMAC-SHA256 request signing secret | `change-me-...` |
| `AI_TEACHER_CONTEXT_SECRET` | Secret verifying NestJS-minted delegated Teacher Context tokens | `change-me-...` |
| `REDIS_URL` | Redis URI for LangGraph checkpoints and replay guard | `redis://localhost:6379/0` |
| `ELASTICSEARCH_URL` | Elasticsearch 8.x URI for hybrid knowledge RAG | `http://localhost:9200` |
| `MODEL_REGISTRY_PATH` | Path to tiered model definitions JSON | `config/model_tiers.json` |
| `ALLOW_PAID_MODELS` | Permit paid-tier models from `model_tiers.json` | `false` |
| `ALLOW_MOCK_LLM` | Local offline testing flag (forbidden in staging/production) | `false` |
| `GEMINI_API_KEY` | Google Gemini API key (chat, reasoning, vision HMER) | `AIza...` |
| `GROQ_API_KEY` | Groq API key (fast free models, Qwen/Vision, Whisper STT) | `gsk_...` |
| `OPENAI_API_KEY` | OpenAI API key (paid chat models & `tts-1` voice synthesis) | `sk-...` |
| `AGENT_MAX_STEPS` | Maximum LangGraph model steps per turn | `30` (`6` in `.env.example`) |
| `AGENT_MAX_TOOL_CALLS` | Maximum tool calls per turn | `50` (`10` in `.env.example`) |
| `AGENT_MAX_TOKENS_PER_TURN` | Per-turn token guardrail | `128000` |

> **Configuration Note:** `ai_service_auth_secret`, `ai_service_hmac_secret`, and `ai_teacher_context_secret` must match the corresponding secrets configured in `eduvia-backend`.

### 7.4 Running the Application

```bash
# Start FastAPI development server with auto-reload
uv run uvicorn eduvia_ai.main:app --reload --port 8000

# Run via Docker Compose
make up
```

---

## 8. Testing, Linting & Evals

```bash
# Run pytest unit & API test suite
uv run pytest

# Lint & formatting check (Ruff)
uv run ruff check src tests

# Strict static type checking (mypy strict mode)
uv run mypy src

# Run offline evaluation suite
uv run python -m eduvia_ai.evals.cli
```

---

## 9. Deployment, Observability & Operations

- **Observability**: Configured with OpenTelemetry OTLP exporter (`configure_otel` tracing to Grafana Tempo), structured JSON logging via `structlog` (`register_correlation_middleware`), and Prometheus metrics at `/metrics`.
- **Containerization**: Built from a multi-stage non-root `python:3.12-slim` + `uv` [`Dockerfile`](./Dockerfile) with a built-in `/v1/health` healthcheck.
- **Kubernetes (AWS K3s)**: Manifests under [`infrastructure/k8s/`](./infrastructure/k8s/) include `Deployment`, `HPA`, and `NetworkPolicy`. Automated SSH/K3s deployment is wired via [`Makefile`](./Makefile):
  ```bash
  make deploy-stack   # Sync .env.production, build tagged image on EC2, import into K3s, apply manifests & rollout
  make logs           # Follow eduvia-ai pod logs
  ```

---

## License

This software is proprietary and confidential. All rights reserved. Unauthorized copying, distribution, or modification is strictly prohibited.
