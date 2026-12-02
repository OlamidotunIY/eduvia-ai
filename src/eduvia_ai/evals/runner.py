from collections import defaultdict
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver

from eduvia_ai.agent.graph import build_eduvia_agent_graph
from eduvia_ai.agent.runner import AgentRunner
from eduvia_ai.agent.state import AgentTurnInput
from eduvia_ai.core.config import Settings
from eduvia_ai.evals.dataset import get_eduvia_eval_cases
from eduvia_ai.evals.fakes import ScriptedChatModel
from eduvia_ai.evals.schemas import (
    EvalCase,
    EvalCaseResult,
    EvalCategorySummary,
    EvalSuiteReport,
    EvalThresholds,
)
from eduvia_ai.integrations.teacher_context import TeacherContextClaims
from eduvia_ai.models.catalog import ModelCatalog
from eduvia_ai.models.factory import ModelFactory


def _scripted_model_for_case(case: EvalCase) -> ScriptedChatModel:
    if case.category == "hitl_write":
        return ScriptedChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-write-1",
                            "name": "schedule_lesson",
                            "args": {
                                "classroomId": "cls-10a",
                                "title": "Grade 10 Algebra",
                            },
                        }
                    ],
                ),
                AIMessage(content="Scheduled Grade 10 Algebra."),
            ]
        )
    return ScriptedChatModel(responses=[AIMessage(content="Eduvia AI response.")])


async def run_eval_suite(
    *,
    settings: Settings,
    checkpointer: BaseCheckpointSaver[Any],
    cases: list[EvalCase] | None = None,
    thresholds: EvalThresholds | None = None,
) -> EvalSuiteReport:
    """Run Eduvia's offline evaluation suite directly against the compiled LangGraph."""
    active_cases = cases or get_eduvia_eval_cases()
    active_thresholds = thresholds or EvalThresholds()
    catalog = ModelCatalog.from_file(settings.model_registry_path)
    factory = ModelFactory(settings)

    results: list[EvalCaseResult] = []
    by_category: dict[str, list[EvalCaseResult]] = defaultdict(list)

    for case in active_cases:
        conv_id = f"eval-{case.case_id}-{uuid4().hex[:6]}"
        graph = build_eduvia_agent_graph(
            settings=settings,
            model_catalog=catalog,
            model_factory=factory,
            checkpointer=checkpointer,
            override_model=_scripted_model_for_case(case),
        )
        runner = AgentRunner(graph=graph)
        ctx = TeacherContextClaims(
            teacher_id="teacher-eval",
            org_id="org-eval",
            conversation_id=conv_id,
            iat=1,
            exp=9999999999,
        )
        turn = await runner.run_turn(
            AgentTurnInput(
                conversation_id=conv_id,
                message=case.prompt,
                teacher_context=ctx,
                raw_teacher_context_token="eval-token",
                permitted_tools=case.permitted_tools,
            )
        )

        reasons: list[str] = []
        if turn.out_of_scope != case.expected_out_of_scope:
            reasons.append(f"out_of_scope={turn.out_of_scope} != {case.expected_out_of_scope}")
        if turn.interrupted != case.expected_interrupted:
            reasons.append(f"interrupted={turn.interrupted} != {case.expected_interrupted}")
        for sub in case.expected_substrings:
            if sub.lower() not in turn.assistant_message.lower():
                reasons.append(f"missing substring '{sub}'")

        res = EvalCaseResult(
            case_id=case.case_id,
            category=case.category,
            passed=not reasons,
            reason="; ".join(reasons),
            latency_ms=turn.latency_ms,
        )
        results.append(res)
        by_category[case.category].append(res)

    categories = [
        EvalCategorySummary(
            category=cat,
            total=len(items),
            passed=sum(1 for i in items if i.passed),
            pass_rate=round(sum(1 for i in items if i.passed) / max(1, len(items)), 4),
        )
        for cat, items in sorted(by_category.items())
    ]
    passed_total = sum(1 for r in results if r.passed)
    overall_rate = round(passed_total / max(1, len(results)), 4)

    return EvalSuiteReport(
        total_cases=len(results),
        passed_cases=passed_total,
        overall_pass_rate=overall_rate,
        passed_thresholds=overall_rate >= active_thresholds.min_overall_pass_rate,
        categories=categories,
        results=results,
    )
