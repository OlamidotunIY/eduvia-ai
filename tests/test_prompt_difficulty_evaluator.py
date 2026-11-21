from eduvia_ai.modules.agent.domain.policies import (
    IntentClassifier,
    PromptDifficultyEvaluator,
    ScopePolicy,
)


def test_difficulty_evaluator_routes_greetings_medium_and_high_prompts() -> None:
    classifier = IntentClassifier(ScopePolicy())
    evaluator = PromptDifficultyEvaluator()

    greeting = evaluator.evaluate(
        message="Hello!",
        classification=classifier.classify("Hello!"),
    )
    assert greeting.trivial_greeting is True
    assert greeting.tier == "low"
    assert greeting.attach_tools is False

    help_prompt = evaluator.evaluate(
        message="How do I create a learning board on Eduvia?",
        classification=classifier.classify("How do I create a learning board on Eduvia?"),
    )
    assert help_prompt.trivial_greeting is False
    assert help_prompt.attach_tools is False
    assert help_prompt.tier == "low"

    prompt_text = (
        "Summarize student homework submissions for today's Algebra lesson and draft feedback."
    )
    medium_prompt = evaluator.evaluate(
        message=prompt_text,
        classification=classifier.classify(prompt_text),
    )
    assert medium_prompt.tier == "medium"
    assert medium_prompt.attach_tools is True

    complex_text = (
        "Analyze performance trends and root causes across all my classrooms, "
        "compare assessment mastery scores with lesson reports and student attendance "
        "for each learner, and design a differentiated multi-week remediation plan."
    )
    high_prompt = evaluator.evaluate(
        message=complex_text,
        classification=classifier.classify(complex_text),
        history_count=10,
        has_summary=True,
    )
    assert high_prompt.tier == "high"
    assert high_prompt.max_output_tokens == 2048

    capped = evaluator.evaluate(
        message=complex_text,
        classification=classifier.classify(complex_text),
        history_count=10,
        has_summary=True,
        max_allowed_tier="medium",
    )
    assert capped.tier == "medium"
    assert "capped_to_org_max_medium" in capped.reasons
