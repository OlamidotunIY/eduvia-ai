from fastapi import APIRouter, Depends, Query, Request

from eduvia_ai.modules.knowledge.application.use_cases import (
    DeleteKnowledgeDocumentUseCase,
    IngestKnowledgeDocumentUseCase,
    RetrieveKnowledgeContextUseCase,
)
from eduvia_ai.modules.knowledge.domain.models import (
    IngestionResult,
    KnowledgeDocumentInput,
)
from eduvia_ai.modules.knowledge.presentation.schemas import (
    IngestKnowledgeRequest,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)
from eduvia_ai.shared.presentation.http.dependencies import verify_service_auth

knowledge_router = APIRouter(
    prefix="/knowledge",
    tags=["knowledge"],
    dependencies=[Depends(verify_service_auth)],
)


@knowledge_router.post("/ingest", response_model=IngestionResult)
async def ingest_document(
    request: Request,
    payload: IngestKnowledgeRequest,
) -> IngestionResult:
    use_case: IngestKnowledgeDocumentUseCase = (
        request.app.state.container.ingest_knowledge_document
    )
    return await use_case.execute(
        KnowledgeDocumentInput(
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


@knowledge_router.delete("/{document_id}")
async def delete_document(
    request: Request,
    document_id: str,
    org_id: str | None = Query(default=None),
) -> dict[str, int | str]:
    use_case: DeleteKnowledgeDocumentUseCase = (
        request.app.state.container.delete_knowledge_document
    )
    deleted = await use_case.execute(document_id=document_id, org_id=org_id)
    return {"document_id": document_id, "deleted_chunks": deleted}


@knowledge_router.post("/search", response_model=KnowledgeSearchResponse)
async def search_knowledge(
    request: Request,
    payload: KnowledgeSearchRequest,
) -> KnowledgeSearchResponse:
    use_case: RetrieveKnowledgeContextUseCase = (
        request.app.state.container.retrieve_knowledge_context
    )
    result = await use_case.execute(
        query=payload.query,
        org_id=payload.org_id,
        top_k=payload.top_k,
        doc_types=payload.doc_types,
    )
    return KnowledgeSearchResponse(
        passages=result.passages,
        formatted_context=result.formatted_context,
    )
