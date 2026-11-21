import struct

from eduvia_ai.modules.voice.domain.models import SpeechSynthesisResult
from eduvia_ai.modules.voice.domain.ports import TextToSpeechPort


class SilentWavTtsAdapter(TextToSpeechPort):
    """Produces a valid minimal 16-bit PCM WAV payload when paid TTS is disabled."""

    @staticmethod
    def _build_wav(sample_rate: int = 16000, num_samples: int = 1600) -> bytes:
        data_size = num_samples * 2
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_size,
            b"WAVE",
            b"fmt ",
            16,
            1,  # PCM
            1,  # Mono
            sample_rate,
            sample_rate * 2,
            2,
            16,
            b"data",
            data_size,
        )
        return header + (b"\x00" * data_size)

    async def synthesize(
        self,
        *,
        text: str,
        voice_name: str = "alloy",
    ) -> SpeechSynthesisResult:
        return SpeechSynthesisResult(
            audio_bytes=self._build_wav(),
            mime_type="audio/wav",
            provider="local-wav",
            model="silent-wav-v1",
        )
