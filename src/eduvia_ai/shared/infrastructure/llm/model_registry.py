import json
from pathlib import Path

from eduvia_ai.shared.domain.errors import ConfigurationError
from eduvia_ai.shared.domain.models import ModelCatalogEntry, ModelTierLevel

_TIER_CASCADE: dict[ModelTierLevel, tuple[ModelTierLevel, ...]] = {
    "high": ("high", "medium", "low"),
    "medium": ("medium", "low", "high"),
    "low": ("low", "medium"),
}

_TIER_RANK: dict[ModelTierLevel, int] = {
    "low": 1,
    "medium": 2,
    "high": 3,
}


class ModelRegistry:
    """Externalized config-driven registry ranking active models per capability tier."""

    def __init__(
        self,
        entries: list[ModelCatalogEntry],
        *,
        allow_paid_models: bool = False,
    ) -> None:
        self._entries = [e for e in entries if e.enabled]
        self._allow_paid_models = allow_paid_models

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        allow_paid_models: bool = False,
    ) -> "ModelRegistry":
        resolved = cls._resolve_path(path)
        if not resolved.exists():
            raise ConfigurationError(f"Model registry config not found: {resolved}")
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        entries = [ModelCatalogEntry.model_validate(item) for item in raw.get("models", [])]
        return cls(entries, allow_paid_models=allow_paid_models)

    @staticmethod
    def _resolve_path(path: str | Path) -> Path:
        candidate = Path(path)
        if candidate.is_absolute() or candidate.exists():
            return candidate
        repo_root = Path(__file__).resolve().parents[4]
        return repo_root / candidate

    @property
    def entries(self) -> list[ModelCatalogEntry]:
        return list(self._entries)

    def candidates_for_tier(
        self,
        *,
        requested_tier: ModelTierLevel,
        max_allowed_tier: ModelTierLevel = "high",
        available_providers: set[str],
        require_tools: bool = False,
        preferred_provider: str | None = None,
    ) -> list[ModelCatalogEntry]:
        max_rank = _TIER_RANK[max_allowed_tier]
        effective_tier = (
            requested_tier if _TIER_RANK[requested_tier] <= max_rank else max_allowed_tier
        )
        cascade_order = tuple(
            tier for tier in _TIER_CASCADE[effective_tier] if _TIER_RANK[tier] <= max_rank
        )

        ordered: list[ModelCatalogEntry] = []
        seen_keys: set[tuple[str, str]] = set()

        for tier in cascade_order:
            tier_entries = [
                entry
                for entry in self._entries
                if entry.tier == tier
                and entry.provider in available_providers
                and (self._allow_paid_models or entry.cost_tier == "free")
                and (not require_tools or entry.supports_tools)
            ]
            tier_entries.sort(
                key=lambda item: (
                    0 if preferred_provider and item.provider == preferred_provider else 1,
                    0 if item.cost_tier == "free" else 1,
                    item.priority,
                )
            )
            for entry in tier_entries:
                dedupe_key = (entry.provider, entry.id)
                if dedupe_key not in seen_keys:
                    seen_keys.add(dedupe_key)
                    ordered.append(entry)

        return ordered
