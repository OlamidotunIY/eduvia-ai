import json
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field


class _KnowledgeSearchArgs(BaseModel):
    query: str = Field(min_length=1, description="Question or topic to search in Eduvia docs.")
    top_k: int = Field(default=4, ge=1, le=10, description="Number of passages to retrieve.")


def build_knowledge_search_tool(
    *,
    retrieve_fn: Callable[..., Awaitable[Any]],
    org_id: str,
) -> BaseTool:
    """Build a native LangChain tool that searches Eduvia's hybrid RAG knowledge base."""

    async def _search(query: str, top_k: int = 4) -> str:
        result = await retrieve_fn(query=query, org_id=org_id, top_k=top_k)
        passages = [
            {
                "document_id": p.document_id,
                "title": p.title,
                "source_uri": p.source_uri,
                "excerpt": p.content[:400],
            }
            for p in getattr(result, "passages", [])
        ]
        return json.dumps({"results": passages, "count": len(passages)})

    return StructuredTool.from_function(
        coroutine=_search,
        name="search_knowledge_base",
        description=(
            "Search Eduvia platform guides, policies, and organization knowledge documents "
            "for verified documentation and citations."
        ),
        args_schema=_KnowledgeSearchArgs,
        metadata={"mode": "read", "category": "knowledge"},
    )
