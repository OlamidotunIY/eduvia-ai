from eduvia_ai.modules.knowledge.domain.ports import KnowledgeStorePort


class DeleteKnowledgeDocumentUseCase:
    """Deletes indexed chunks for a global or organization-owned knowledge document."""

    def __init__(self, *, store: KnowledgeStorePort) -> None:
        self._store = store

    async def execute(self, *, document_id: str, org_id: str | None) -> int:
        return await self._store.delete_document(document_id=document_id, org_id=org_id)
