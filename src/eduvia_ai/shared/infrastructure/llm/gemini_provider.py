from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from eduvia_ai.shared.infrastructure.llm.langchain_chat_adapter import LangChainChatAdapter


class GeminiProvider(LangChainChatAdapter):
    """Google Gemini LLM adapter powered by langchain-google-genai."""

    def __init__(
        self,
        *,
        api_key: str,
        default_model: str = "gemini-2.5-flash",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key and chat_model is None:
            raise ValueError("Gemini API key must not be empty.")

        def _build(model_name: str, temperature: float, max_output_tokens: int) -> BaseChatModel:
            return ChatGoogleGenerativeAI(
                google_api_key=cleaned_key,
                model=model_name,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                timeout=timeout_seconds,
                max_retries=max_retries,
            )

        super().__init__(
            provider_name="gemini",
            default_model=default_model,
            timeout_seconds=timeout_seconds,
            model_factory=_build if chat_model is None else None,
            chat_model=chat_model,
        )
