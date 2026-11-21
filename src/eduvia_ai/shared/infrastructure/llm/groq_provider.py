from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from pydantic import SecretStr

from eduvia_ai.shared.infrastructure.llm.langchain_chat_adapter import LangChainChatAdapter


class GroqProvider(LangChainChatAdapter):
    """Groq LLM adapter powered by langchain-groq for fast open-weight inference."""

    def __init__(
        self,
        *,
        api_key: str,
        default_model: str = "llama-3.3-70b-versatile",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key and chat_model is None:
            raise ValueError("Groq API key must not be empty.")

        def _build(model_name: str, temperature: float, max_output_tokens: int) -> BaseChatModel:
            return ChatGroq.model_validate(
                {
                    "groq_api_key": SecretStr(cleaned_key),
                    "model_name": model_name,
                    "temperature": temperature,
                    "max_tokens": max_output_tokens,
                    "request_timeout": timeout_seconds,
                    "max_retries": max_retries,
                }
            )

        super().__init__(
            provider_name="groq",
            default_model=default_model,
            timeout_seconds=timeout_seconds,
            model_factory=_build if chat_model is None else None,
            chat_model=chat_model,
        )
