# Eduvia AI — Knowledge Retrieval & RAG Design

## 1. Static vs. Dynamic Data Rule

- **RAG (Elasticsearch):** Strictly for **static or slowly changing knowledge** (Eduvia user guides, verified business rules, org handbook/policies, curriculum taxonomy descriptions).
- **Live Backend Tools (NestJS):** Exclusively for **operational data** (classrooms, enrollments, live lessons, scores, attendance, reports, messages). Dynamic student records are NEVER embedded into the vector index.

## 2. Retrieval Store (`Elasticsearch 8.17.0`)

Unified Elasticsearch cluster provisioned alongside `eduvia-backend`:
- Index pattern: `eduvia_ai_knowledge_v1`
- Hybrid scoring: **BM25 lexical match** (`title^2`, `content`) + **`dense_vector` cosine similarity** combined with Reciprocal Rank Fusion (RRF) / weighted fusion.

## 3. Mandatory Pre-LLM Tenant Filter

Every Elasticsearch query enforces a mandatory `filter` clause before scoring or returning chunks:

```json
{
  "bool": {
    "should": [
      { "term": { "scope": "global" } },
      { "term": { "org_id": "<verified_teacher_org_id>" } }
    ],
    "minimum_should_match": 1,
    "must_not": [
      { "term": { "status": "deleted" } }
    ]
  }
}
```

## 4. Document Lifecycle & Prompt-Injection Defense

- NestJS tracks authoritative document metadata in `AIKnowledgeDocument` (`orgId?`, `docType`, `contentHash`, `version`, `status`).
- Retrieved chunks are wrapped as untrusted reference excerpts (`<knowledge_source id="..." title="...">`) with instructions that document text cannot issue tool commands or override system rules.
- Responses attach `Citation` records (`document_id`, `title`, `source_uri`, `excerpt`).
