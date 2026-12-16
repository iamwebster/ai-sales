import os
from groq import AsyncGroq

_client: AsyncGroq | None = None


def _get_client() -> AsyncGroq:
    global _client
    if _client is None:
        _client = AsyncGroq(api_key=os.environ["GROQ_API_KEY"], timeout=30.0, max_retries=1)
    return _client


async def transcribe(audio_bytes: bytes, filename: str = "voice.ogg") -> str:
    response = await _get_client().audio.transcriptions.create(
        file=(filename, audio_bytes),
        model="whisper-large-v3",
        language="ru",
    )
    return response.text
