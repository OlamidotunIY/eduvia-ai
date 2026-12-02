import asyncio
import base64
from collections.abc import AsyncIterator

from eduvia_ai.agent.runner import AgentRunner
from eduvia_ai.agent.state import AgentTurnInput
from eduvia_ai.core.errors import EduviaAiError
from eduvia_ai.voice.schemas import VoiceStreamEvent, VoiceTurnInput
from eduvia_ai.voice.stt import SpeechToTextProtocol
from eduvia_ai.voice.tts import TextToSpeechProtocol
from eduvia_ai.voice.validator import VoiceAudioValidator


class VoiceStreamSession:
    """Real-time WebSocket streaming voice session with VAD commit and barge-in."""

    def __init__(
        self,
        *,
        stt_provider: SpeechToTextProtocol,
        tts_provider: TextToSpeechProtocol,
        agent_runner: AgentRunner,
        validator: VoiceAudioValidator | None = None,
    ) -> None:
        self._stt = stt_provider
        self._tts = tts_provider
        self._runner = agent_runner
        self._validator = validator or VoiceAudioValidator()

    async def process_utterance(
        self,
        voice_input: VoiceTurnInput,
        *,
        barge_in_event: asyncio.Event | None = None,
    ) -> AsyncIterator[VoiceStreamEvent]:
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

        yield VoiceStreamEvent(
            event="transcript",
            data={
                "text": transcript.text,
                "provider": transcript.provider,
                "model": transcript.model,
            },
        )

        agent_input = AgentTurnInput(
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

        async for ev in self._runner.stream_turn(agent_input):
            if barge_in_event is not None and barge_in_event.is_set():
                yield VoiceStreamEvent(event="status", data={"phase": "interrupted_by_barge_in"})
                return

            if ev.event == "done":
                final_text = str(ev.data.get("assistant_message") or "")
                if voice_input.synthesize_audio and final_text.strip():
                    synth = await self._tts.synthesize(
                        text=final_text,
                        voice_name=voice_input.voice_name,
                    )
                    if barge_in_event is not None and barge_in_event.is_set():
                        yield VoiceStreamEvent(
                            event="status", data={"phase": "interrupted_by_barge_in"}
                        )
                        return
                    yield VoiceStreamEvent(
                        event="audio_chunk",
                        data={
                            "audio_base64": base64.b64encode(synth.audio_bytes).decode("ascii"),
                            "mime_type": synth.mime_type,
                            "provider": synth.provider,
                        },
                    )
                yield VoiceStreamEvent(event="done", data=ev.data)
                return

            yield VoiceStreamEvent(event=ev.event, data=ev.data)
