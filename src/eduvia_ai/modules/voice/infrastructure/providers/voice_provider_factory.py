from eduvia_ai.modules.voice.domain.ports import SpeechToTextPort, TextToSpeechPort
from eduvia_ai.modules.voice.infrastructure.providers.groq_whisper_stt_adapter import (
    GroqWhisperSttAdapter,
)
from eduvia_ai.modules.voice.infrastructure.providers.mock_stt_adapter import (
    InMemoryMockSttAdapter,
)
from eduvia_ai.modules.voice.infrastructure.providers.openai_stt_adapter import (
    OpenAiSttAdapter,
)
from eduvia_ai.modules.voice.infrastructure.providers.openai_tts_adapter import (
    OpenAiTtsAdapter,
)
from eduvia_ai.modules.voice.infrastructure.providers.silent_wav_tts_adapter import (
    SilentWavTtsAdapter,
)
from eduvia_ai.shared.infrastructure.config import Settings


def build_stt_provider(settings: Settings) -> SpeechToTextPort:
    if settings.groq_api_key:
        return GroqWhisperSttAdapter(
            api_key=settings.groq_api_key.get_secret_value(),
            timeout_seconds=settings.groq_timeout_seconds,
        )
    if settings.allow_paid_models and settings.openai_api_key:
        return OpenAiSttAdapter(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout_seconds=settings.openai_timeout_seconds,
        )
    return InMemoryMockSttAdapter()


def build_tts_provider(settings: Settings) -> TextToSpeechPort:
    if settings.allow_paid_models and settings.openai_api_key:
        return OpenAiTtsAdapter(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout_seconds=settings.openai_timeout_seconds,
        )
    return SilentWavTtsAdapter()
