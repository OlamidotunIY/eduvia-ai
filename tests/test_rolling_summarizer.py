from eduvia_ai.modules.agent.infrastructure.memory import RollingConversationSummarizer
from eduvia_ai.shared.domain.models import ChatMessage


def test_rolling_summarizer_compacts_history_only_beyond_window() -> None:
    summarizer = RollingConversationSummarizer(window_size=4, max_summary_chars=400)

    short = summarizer.summarize_if_needed(
        existing_summary=None,
        messages=[ChatMessage(role="user", content="Hello")],
        latest_user_message="How are students doing?",
        latest_assistant_message="All students completed lesson 1.",
    )
    assert short is None

    long_history = [
        ChatMessage(role="user", content="Check Algebra classroom attendance."),
        ChatMessage(role="assistant", content="Attendance was 92 percent."),
        ChatMessage(role="user", content="What about Geometry quiz results?"),
        ChatMessage(role="assistant", content="Average score was 84 percent."),
    ]
    summary = summarizer.summarize_if_needed(
        existing_summary="Prior term focused on fractions.",
        messages=long_history,
        latest_user_message="Summarize weak topics.",
        latest_assistant_message="Students struggled with quadratic factoring.",
    )
    assert summary is not None
    assert "Prior term focused on fractions." in summary
    assert "Students struggled with quadratic factoring." in summary
