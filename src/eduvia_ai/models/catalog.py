import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from eduvia_ai.core.errors import ConfigurationError

ModelTier = Literal["low", "medium", "high"]
EffortSelection = Literal["low", "medium", "high", "auto"]

_TIER_CASCADE: dict[ModelTier, tuple[ModelTier, ...]] = {
    "high": ("high", "medium", "low"),
    "medium": ("medium", "low", "high"),
    "low": ("low", "medium"),
}

_TIER_RANK: dict[ModelTier, int] = {
    "low": 1,
    "medium": 2,
    "high": 3,
}


class ModelSpec(BaseModel):
    """Single model entry loaded from config/model_tiers.json."""

    id: str = Field(min_length=1)
    provider: Literal["gemini", "groq", "openai"]
    tier: ModelTier
    cost_tier: Literal["free", "paid"] = "free"
    priority: int = Field(default=1, ge=1)
    enabled: bool = True
    supports_tools: bool = True
    max_context_tokens: int = Field(default=128000, ge=1024)
    max_output_tokens: int = Field(default=1200, ge=128)
    input_cost_per_1m: float = Field(default=0.0, ge=0.0)
    output_cost_per_1m: float = Field(default=0.0, ge=0.0)


class ModelCatalog:
    """Config-driven catalog ranking active LangChain models per capability tier."""

    def __init__(
        self,
        entries: list[ModelSpec],
        *,
        allow_paid_models: bool = False,
    ) -> None:
        self._entries = [e for e in entries if e.enabled]
        self._allow_paid_models = allow_paid_models
        self._by_id: dict[str, ModelSpec] = {e.id: e for e in self._entries}

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        allow_paid_models: bool = False,
    ) -> "ModelCatalog":
        resolved = cls._resolve_path(path)
        if not resolved.exists():
            raise ConfigurationError(f"Model catalog config not found: {resolved}")
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        entries = [ModelSpec.model_validate(item) for item in raw.get("models", [])]
        return cls(entries, allow_paid_models=allow_paid_models)

    @staticmethod
    def _resolve_path(path: str | Path) -> Path:
        candidate = Path(path)
        if candidate.is_absolute() or candidate.exists():
            return candidate
        repo_root = Path(__file__).resolve().parents[3]
        return repo_root / candidate

    @property
    def entries(self) -> list[ModelSpec]:
        return list(self._entries)

    def get_by_id(self, model_id: str | None) -> ModelSpec | None:
        if not model_id:
            return None
        return self._by_id.get(model_id)

    def candidates_for_tier(
        self,
        *,
        requested_tier: ModelTier,
        max_allowed_tier: ModelTier = "high",
        available_providers: set[str],
        require_tools: bool = True,
        preferred_provider: str | None = None,
    ) -> list[ModelSpec]:
        max_rank = _TIER_RANK[max_allowed_tier]
        effective_tier = (
            requested_tier if _TIER_RANK[requested_tier] <= max_rank else max_allowed_tier
        )

        # Low effort strictly uses ALL enabled free models (Gemini + Groq) so if any
        # single free model fails mid-session, fallback seamlessly tries the next free model.
        if effective_tier == "low":
            free_matches = [
                entry
                for entry in self._entries
                if entry.cost_tier == "free"
                and entry.provider in available_providers
                and (not require_tools or entry.supports_tools)
            ]
            free_matches.sort(
                key=lambda item: (
                    0 if preferred_provider and item.provider == preferred_provider else 1,
                    item.priority,
                    0 if item.tier == "medium" else 1,
                )
            )
            ordered_free: list[ModelSpec] = []
            seen_free: set[tuple[str, str]] = set()
            for entry in free_matches:
                key = (entry.provider, entry.id)
                if key not in seen_free:
                    seen_free.add(key)
                    ordered_free.append(entry)
            return ordered_free

        cascade = tuple(t for t in _TIER_CASCADE[effective_tier] if _TIER_RANK[t] <= max_rank)

        ordered: list[ModelSpec] = []
        seen: set[tuple[str, str]] = set()
        for tier in cascade:
            matches = [
                entry
                for entry in self._entries
                if entry.tier == tier
                and entry.provider in available_providers
                and (self._allow_paid_models or entry.cost_tier == "free")
                and (not require_tools or entry.supports_tools)
            ]
            matches.sort(
                key=lambda item: (
                    0 if preferred_provider and item.provider == preferred_provider else 1,
                    0 if item.cost_tier == "free" else 1,
                    item.priority,
                )
            )
            for entry in matches:
                key = (entry.provider, entry.id)
                if key not in seen:
                    seen.add(key)
                    ordered.append(entry)
        return ordered
