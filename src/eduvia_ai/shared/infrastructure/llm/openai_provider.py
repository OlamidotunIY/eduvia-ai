from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from eduvia_ai.shared.infrastructure.llm.langchain_chat_adapter import LangChainChatAdapter


class OpenAIProvider(LangChainChatAdapter):
    """OpenAI LLM adapter powered by langchain-openai."""

    def __init__(
        self,
        *,
        api_key: str,
        default_model: str = "gpt-4.1-mini",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key and chat_model is None:
            raise ValueError("OpenAI API key must not be empty.")

        def _build(model_name: str, temperature: float, max_output_tokens: int) -> BaseChatModel:
            return ChatOpenAI.model_validate(
                {
                    "openai_api_key": SecretStr(cleaned_key),
                    "model_name": model_name,
                    "temperature": temperature,
                    "max_tokens": max_output_tokens,
                    "request_timeout": timeout_seconds,
                    "max_retries": max_retries,
                    "stream_usage": True,
                }
            )

        super().__init__(
            provider_name="openai",
            default_model=default_model,
            timeout_seconds=timeout_seconds,
            model_factory=_build if chat_model is None else None,
            chat_model=chat_model,
        )
