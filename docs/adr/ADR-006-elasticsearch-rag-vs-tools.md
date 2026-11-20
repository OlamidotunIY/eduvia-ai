# ADR-006: Elasticsearch Hybrid RAG for Static Docs vs. Live Tools for Operational Data

- **Status:** Accepted
- **Context:** `eduvia-backend` already provisions Elasticsearch (`8.17.0`). Mixing dynamic student scores/schedules into vector stores causes stale data and hallucinated metrics.
- **Decision:** Use Elasticsearch hybrid retrieval (`dense_vector` + BM25) with mandatory pre-LLM `org_id`/global filters exclusively for static docs/policies; query operational records live from NestJS backend tools with deterministic NestJS calculations.
- **Consequences:** Unified search/RAG infrastructure and zero stale operational hallucinations.
