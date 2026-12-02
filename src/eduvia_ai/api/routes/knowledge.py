from fastapi import APIRouter, Depends, Query, Request

from eduvia_ai.api.deps import verify_service_auth
from eduvia_ai.api.schemas.knowledge import (
    IngestKnowledgeRequest,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)
from eduvia_ai.core.runtime import AppRuntime
from eduvia_ai.rag.schemas import IngestionResult, KnowledgeDocument

router = APIRouter(
    prefix="/knowledge",
    tags=["knowledge"],
    dependencies=[Depends(verify_service_auth)],
)


@router.post("/ingest", response_model=IngestionResult)
async def ingest_document(
    request: Request,
    payload: IngestKnowledgeRequest,
) -> IngestionResult:
    runtime: AppRuntime = request.app.state.runtime
    return await runtime.knowledge.ingest(
        KnowledgeDocument(
            document_id=payload.document_id,
            org_id=payload.org_id,
            scope=payload.scope,
            doc_type=payload.doc_type,
            title=payload.title,
            source_uri=payload.source_uri,
            content=payload.content,
            content_hash=payload.content_hash,
            version=payload.version,
        )
    )


@router.delete("/{document_id}")
async def delete_document(
    request: Request,
    document_id: str,
    org_id: str | None = Query(default=None),
) -> dict[str, int | str]:
    runtime: AppRuntime = request.app.state.runtime
    deleted = await runtime.knowledge.delete(document_id=document_id, org_id=org_id)
    return {"document_id": document_id, "deleted_chunks": deleted}


@router.post("/search", response_model=KnowledgeSearchResponse)
async def search_knowledge(
    request: Request,
    payload: KnowledgeSearchRequest,
) -> KnowledgeSearchResponse:
    runtime: AppRuntime = request.app.state.runtime
    result = await runtime.knowledge.retrieve(
        query=payload.query,
        org_id=payload.org_id,
        top_k=payload.top_k,
        doc_types=payload.doc_types,
    )
    return KnowledgeSearchResponse(
        passages=result.passages,
        formatted_context=result.formatted_context,
    )
