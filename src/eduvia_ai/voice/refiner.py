import asyncio
import logging
from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage

from eduvia_ai.models.catalog import ModelCatalog
from eduvia_ai.models.factory import ModelFactory

logger = logging.getLogger(__name__)

_REFINER_SYSTEM_PROMPT = (
    "You clean up raw speech-to-text dictation for Eduvia (an education and classroom management platform).\n"
    "Rules:\n"
    "1. Fix obvious speech-to-text phonetic or number mishearings using context "
    "(e.g., '16 minutes, which is like an hour' -> '60 minutes, which is like an hour'; "
    "'13 minutes, half an hour' -> '30 minutes, half an hour').\n"
    "2. Remove unrelated background TV, movie, or bystander chatter that clearly does not belong "
    "to the speaker's main request or instruction.\n"
    "3. Remove verbal fillers ('um', 'uh', repeated false starts) and fix punctuation/capitalization.\n"
    "4. Preserve the speaker's exact meaning, tone, names, dates, and details.\n"
    "5. NEVER answer the request, NEVER add explanations, and NEVER wrap the output in quotes. "
    "Return ONLY the cleaned transcript text."
)


class TranscriptRefinerProtocol(Protocol):
    async def refine(
        self,
        raw_text: str,
        *,
        context_hints: list[str] | None = None,
        draft_prefix: str = "",
    ) -> str: ...


class LlmTranscriptRefiner:
    """Fast, fail-safe Stage-2 cleanup pass using a small free low-tier LLM."""

    def __init__(
        self,
        *,
        model_catalog: ModelCatalog,
        model_factory: ModelFactory,
        timeout_seconds: float = 6.0,
    ) -> None:
        self._catalog = model_catalog
        self._factory = model_factory
        self._timeout = timeout_seconds

    async def refine(
        self,
        raw_text: str,
        *,
        context_hints: list[str] | None = None,
        draft_prefix: str = "",
    ) -> str:
        cleaned_raw = raw_text.strip()
        if not cleaned_raw or len(cleaned_raw.split()) < 3:
            return cleaned_raw

        available = self._factory.configured_providers()
        candidates = self._catalog.candidates_for_tier(
            requested_tier="low",
            max_allowed_tier="low",
            available_providers=available,
            require_tools=False,
        )
        if not candidates:
            return cleaned_raw

        spec = candidates[0]
        model = self._factory.create(spec, max_tokens=min(512, max(128, len(cleaned_raw) * 2)))

        user_parts: list[str] = []
        if context_hints:
            user_parts.append(f"App context: {', '.join(context_hints[:8])}")
        if draft_prefix.strip():
            user_parts.append(f"Existing draft before dictation: {draft_prefix.strip()}")
        user_parts.append(f"Raw dictation:\n{cleaned_raw}")

        messages = [
            SystemMessage(content=_REFINER_SYSTEM_PROMPT),
            HumanMessage(content="\n\n".join(user_parts)),
        ]

        try:
            response = await asyncio.wait_for(
                model.ainvoke(messages),
                timeout=self._timeout,
            )
            content = response.content if isinstance(response.content, str) else ""
            refined = content.strip().strip('"').strip("'").strip()
            if refined:
                return refined
        except Exception as exc:
            logger.warning("Transcript refiner fell back to raw STT: %s", exc)

        return cleaned_raw
