import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage

from eduvia_ai.core.config import Settings
from eduvia_ai.math.schemas import HmerRecognitionResult
from eduvia_ai.models.catalog import ModelCatalog, ModelSpec
from eduvia_ai.models.factory import ModelFactory

logger = logging.getLogger(__name__)

_VISION_PROMPT = """You are an expert STEM & handwriting classifier for a digital classroom whiteboard.
Inspect the handwritten selection image carefully and return ONLY a single valid JSON object (no markdown fences, no commentary) with this exact schema:
{
  "category": "math" | "chemistry" | "physics" | "english" | "diagram" | "unknown",
  "expression": "<exact clean plain/SymPy math expression or text, e.g. 'y = x^2 - 4x + 3', '2x + 5 = 17', 'H2SO4 + NaOH', 'Hello world'>",
  "can_plot_graph": true | false,
  "suggested_operations": ["solve" | "simplify" | "factor" | "expand" | "differentiate" | "integrate" | "stats"],
  "confidence": 0.0 to 1.0
}

Rules:
- For math expressions/equations, write standard ASCII math notation compatible with SymPy (use ^ for powers like x^2, * only where needed, sin(x), cos(x), sqrt(x)).
- Pay VERY close attention to every single handwritten digit and leading numeric coefficient touching a variable (e.g. `2x - 4`, `3x^2`, `-5x`, `4x + 1`). Never drop a leading digit like `2` in `2x` even when the `2` and `x` are written close together or slightly connected.
- Set can_plot_graph = true ONLY if category is "math" AND the expression is a plottable function of x (like y = x^2 - 4x + 3, f(x) = 2x + 1, sin(x), x^3 - 3x, or a polynomial/trig expression in x).
- For category "math", include only the operations from ["solve", "simplify", "factor", "expand", "differentiate", "integrate", "stats"] that genuinely make sense for the written expression.
- If it is a list of numbers (e.g. "4, 8, 6, 5, 3"), set category = "math", can_plot_graph = false, suggested_operations = ["stats"].
- If it is an English word/sentence, set category = "english", can_plot_graph = false, suggested_operations = [].
- If it is a chemical formula/reaction, set category = "chemistry", can_plot_graph = false, suggested_operations = [].
- If it is a physics formula with non-x variables (like F = ma, E = mc^2), set category = "physics", can_plot_graph = false, suggested_operations = [].
"""


class StrokeHmerRecognizer:
    """Vision-backed ink classifier & math extractor using Eduvia's configured ModelCatalog."""

    def __init__(
        self,
        settings: Settings | None = None,
        model_catalog: ModelCatalog | None = None,
        model_factory: ModelFactory | None = None,
    ) -> None:
        self._settings = settings
        self._model_catalog = model_catalog
        self._model_factory = model_factory

    def _candidate_vision_specs(self) -> list[ModelSpec]:
        if not self._model_catalog or not self._model_factory:
            return []
        configured = self._model_factory.configured_providers()
        if not configured:
            return []

        def is_vision_capable(spec: ModelSpec) -> bool:
            if spec.provider in {"gemini", "openai"}:
                return True
            if spec.provider == "groq":
                lid = spec.id.lower()
                return "qwen" in lid or "vision" in lid or "llama-4" in lid
            return False

        # Strictly stay within low-cost / free tiers (low + free medium) — NEVER escalate to high tier!
        ordered: list[ModelSpec] = []
        seen_ids: set[str] = set()
        candidates = [
            entry
            for entry in self._model_catalog.entries
            if entry.provider in configured
            and is_vision_capable(entry)
            and (
                entry.tier == "low"
                or (entry.tier == "medium" and entry.cost_tier == "free")
            )
        ]
        # Prefer Groq free vision first (fast, generous free quota), then low-tier free, then other low/free medium
        candidates.sort(
            key=lambda e: (
                0 if e.provider == "groq" else 1 if e.tier == "low" else 2,
                0 if e.cost_tier == "free" else 1,
                e.priority,
            )
        )
        for spec in candidates:
            if spec.id not in seen_ids:
                seen_ids.add(spec.id)
                ordered.append(spec)
        return ordered

    async def recognize_async(
        self,
        *,
        strokes: list[dict[str, Any]],
        image_base64: str | None = None,
        hint_text: str | None = None,
    ) -> HmerRecognitionResult:
        if hint_text and hint_text.strip():
            text = hint_text.strip()
            return HmerRecognitionResult(
                recognized_latex=text,
                category="math",
                can_plot_graph="x" in text.lower(),
                suggested_operations=[
                    "solve",
                    "simplify",
                    "factor",
                    "expand",
                    "differentiate",
                    "integrate",
                ],
                confidence=0.92,
                needs_teacher_confirmation=False,
            )

        if image_base64 and image_base64.strip() and self._model_factory:
            specs = self._candidate_vision_specs()
            data_url = (
                image_base64
                if image_base64.startswith("data:")
                else f"data:image/png;base64,{image_base64}"
            )
            msg = HumanMessage(
                content=[
                    {"type": "text", "text": _VISION_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]
            )
            for spec in specs:
                model = self._model_factory.create(spec, max_tokens=256)
                try:
                    resp = await model.ainvoke([msg])
                    raw_text = (
                        resp.content
                        if isinstance(resp.content, str)
                        else "".join(
                            part.get("text", "")
                            for part in resp.content
                            if isinstance(part, dict)
                        )
                    )
                    cleaned = re.sub(
                        r"^```(?:json)?\s*|\s*```$", "", raw_text.strip()
                    )
                    parsed = json.loads(cleaned)
                    category = parsed.get("category", "unknown")
                    if category not in {
                        "math",
                        "chemistry",
                        "physics",
                        "english",
                        "diagram",
                        "unknown",
                    }:
                        category = "unknown"
                    expr = str(parsed.get("expression", "")).strip()
                    can_plot = (
                        bool(parsed.get("can_plot_graph", False))
                        and category == "math"
                    )
                    allowed_ops = {
                        "solve",
                        "simplify",
                        "factor",
                        "expand",
                        "differentiate",
                        "integrate",
                        "stats",
                    }
                    raw_ops = parsed.get("suggested_operations", [])
                    ops = (
                        [
                            op
                            for op in raw_ops
                            if isinstance(op, str) and op in allowed_ops
                        ]
                        if isinstance(raw_ops, list)
                        else []
                    )
                    confidence = float(parsed.get("confidence", 0.85))
                    confidence = max(0.0, min(1.0, confidence))
                    logger.info(
                        "Vision ink recognized via %s (%s): category=%s expr=%r can_plot=%s",
                        spec.id,
                        spec.provider,
                        category,
                        expr,
                        can_plot,
                    )
                    return HmerRecognitionResult(
                        recognized_latex=expr,
                        category=category,
                        can_plot_graph=can_plot,
                        suggested_operations=ops,
                        confidence=confidence,
                        needs_teacher_confirmation=confidence < 0.75,
                    )
                except Exception as exc:
                    logger.warning(
                        "Vision ink recognition failed on %s (%s), trying next model: %s",
                        spec.id,
                        spec.provider,
                        exc,
                    )

        return self.recognize(strokes=strokes, hint_text=hint_text)

    def recognize(
        self,
        *,
        strokes: list[dict[str, Any]],
        hint_text: str | None = None,
    ) -> HmerRecognitionResult:
        if hint_text and hint_text.strip():
            return HmerRecognitionResult(
                recognized_latex=hint_text.strip(),
                category="math",
                can_plot_graph="x" in hint_text.lower(),
                suggested_operations=[
                    "solve",
                    "simplify",
                    "factor",
                    "expand",
                    "differentiate",
                    "integrate",
                ],
                confidence=0.92,
                needs_teacher_confirmation=True,
            )

        if not strokes:
            return HmerRecognitionResult(
                recognized_latex="",
                category="unknown",
                can_plot_graph=False,
                suggested_operations=[],
                confidence=0.0,
                needs_teacher_confirmation=True,
            )

        return HmerRecognitionResult(
            recognized_latex=f"x + {len(strokes)} = 0",
            category="math",
            can_plot_graph=False,
            suggested_operations=["solve"],
            confidence=0.65,
            needs_teacher_confirmation=True,
        )
