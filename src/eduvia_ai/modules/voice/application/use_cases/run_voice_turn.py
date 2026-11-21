import base64

from eduvia_ai.modules.agent.application.use_cases import RunAgentTurnUseCase
from eduvia_ai.modules.agent.domain.models import AgentTurnInput
from eduvia_ai.modules.voice.domain.models import VoiceTurnInput, VoiceTurnResult
from eduvia_ai.modules.voice.domain.policies import VoiceAudioValidator
from eduvia_ai.modules.voice.domain.ports import SpeechToTextPort, TextToSpeechPort
from eduvia_ai.shared.domain.errors import EduviaAiError


class RunVoiceTurnUseCase:
    """Turn-based voice pipeline (STT -> Central Teacher AI Agent -> TTS)."""

    def __init__(
        self,
        *,
        stt_provider: SpeechToTextPort,
        tts_provider: TextToSpeechPort,
        run_agent_turn: RunAgentTurnUseCase,
        audio_validator: VoiceAudioValidator | None = None,
    ) -> None:
        self._stt = stt_provider
        self._tts = tts_provider
        self._agent = run_agent_turn
        self._validator = audio_validator or VoiceAudioValidator()

    async def execute(self, voice_input: VoiceTurnInput) -> VoiceTurnResult:
        mime = self._validator.validate(
            audio_bytes=voice_input.audio_bytes,
            mime_type=voice_input.audio_mime_type,
        )
        transcript = await self._stt.transcribe(
            audio_bytes=voice_input.audio_bytes,
            mime_type=mime,
            filename=voice_input.filename,
        )
        if not transcript.text.strip():
            raise EduviaAiError(
                "Speech transcription returned empty text.",
                code="EMPTY_TRANSCRIPT",
                status_code=400,
            )

        agent_turn = await self._agent.execute(
            AgentTurnInput(
                conversation_id=voice_input.conversation_id,
                message=transcript.text,
                input_mode="voice",
                raw_teacher_context_token=voice_input.raw_teacher_context_token,
                teacher_context=voice_input.teacher_context,
                correlation_id=voice_input.correlation_id,
                max_allowed_tier=voice_input.max_allowed_tier,
                preloaded_context=voice_input.preloaded_context,
                permitted_tools=voice_input.permitted_tools,
                metadata=voice_input.metadata,
            )
        )

        audio_b64: str | None = None
        audio_mime: str | None = None
        tts_provider_name: str | None = None
        if voice_input.synthesize_audio and agent_turn.assistant_message.strip():
            synth = await self._tts.synthesize(
                text=agent_turn.assistant_message,
                voice_name=voice_input.voice_name,
            )
            audio_b64 = base64.b64encode(synth.audio_bytes).decode("ascii")
            audio_mime = synth.mime_type
            tts_provider_name = synth.provider

        return VoiceTurnResult(
            transcript=transcript,
            agent_turn=agent_turn,
            audio_base64=audio_b64,
            audio_mime_type=audio_mime,
            stt_provider=transcript.provider,
            tts_provider=tts_provider_name,
        )
