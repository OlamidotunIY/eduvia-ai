from typing import Any

from eduvia_ai.shared.domain.errors import AuthorizationError


class ElasticsearchTenantFilterBuilder:
    """Builds mandatory pre-LLM Elasticsearch bool filters enforcing org/global isolation."""

    def build_search_filter(
        self,
        *,
        org_id: str,
        doc_types: list[str] | None = None,
    ) -> dict[str, Any]:
        cleaned_org = org_id.strip()
        if not cleaned_org:
            raise AuthorizationError(
                "Knowledge search requires a verified active organization ID."
            )

        filter_clause: dict[str, Any] = {
            "bool": {
                "should": [
                    {"term": {"scope": "global"}},
                    {"term": {"org_id": cleaned_org}},
                ],
                "minimum_should_match": 1,
                "must_not": [{"term": {"status": "deleted"}}],
            }
        }
        if doc_types:
            filter_clause["bool"]["filter"] = [{"terms": {"doc_type": list(doc_types)}}]
        return filter_clause

    def build_delete_filter(self, *, document_id: str, org_id: str | None) -> dict[str, Any]:
        must_clauses: list[dict[str, Any]] = [{"term": {"document_id": document_id}}]
        if org_id:
            must_clauses.append({"term": {"org_id": org_id.strip()}})
        else:
            must_clauses.append({"term": {"scope": "global"}})
        return {"bool": {"must": must_clauses}}
