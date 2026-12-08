"""Speak text with Kokoro, falling back to pyttsx3."""

from __future__ import annotations

from typing import Any

import sounddevice as sd

KOKORO_LANG = "a"
KOKORO_VOICE = "bm_george"
KOKORO_SPEED = 1.0
KOKORO_SAMPLE_RATE = 24000
KOKORO_REPO = "hexgrad/Kokoro-82M"

_kokoro_pipeline: Any = None
_pyttsx3_engine: Any = None


def _get_kokoro() -> Any:
    """Create the Kokoro pipeline on first use."""
    global _kokoro_pipeline
    if _kokoro_pipeline is None:
        from kokoro import KPipeline

        _kokoro_pipeline = KPipeline(lang_code=KOKORO_LANG, repo_id=KOKORO_REPO)
    return _kokoro_pipeline


def _speak_kokoro(text: str) -> None:
    """Synthesize with Kokoro and play through the speakers."""
    generator = _get_kokoro()(text, voice=KOKORO_VOICE, speed=KOKORO_SPEED)
    for _, _, audio in generator:
        sd.play(audio, samplerate=KOKORO_SAMPLE_RATE)
        sd.wait()


def _speak_pyttsx3(text: str) -> None:
    """Synthesize with the local pyttsx3 engine and play through the speakers."""
    global _pyttsx3_engine
    if _pyttsx3_engine is None:
        import pyttsx3

        _pyttsx3_engine = pyttsx3.init()
    _pyttsx3_engine.say(text)
    _pyttsx3_engine.runAndWait()


def speak(text: str) -> None:
    """Speak text aloud via Kokoro, or pyttsx3 if Kokoro fails."""
    if not text:
        return
    try:
        _speak_kokoro(text)
    except Exception as exc:
        print(f"Kokoro failed ({exc}); falling back to pyttsx3.")
        _speak_pyttsx3(text)
