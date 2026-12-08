"""Record from the mic and transcribe with local Whisper."""

from __future__ import annotations

import tempfile

import numpy as np
import sounddevice as sd
import soundfile as sf
import whisper

SAMPLE_RATE = 16000
DURATION = 10
MODEL_SIZE = "small"
MIC_DEVICE = 1

_model: whisper.Whisper | None = None


def load_model() -> whisper.Whisper:
    """Load the Whisper model once and reuse it."""
    global _model
    if _model is None:
        print("Loading Whisper model... (first time downloads it)")
        _model = whisper.load_model(MODEL_SIZE)
        print("Model ready!\n")
    return _model


def record_audio() -> np.ndarray:
    """Record a fixed-length clip from the configured microphone."""
    print(f"Recording for {DURATION} seconds... SPEAK NOW!")
    audio = sd.rec(
        frames=DURATION * SAMPLE_RATE,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=MIC_DEVICE,
    )
    sd.wait()
    print("Recording done.\n")
    return audio


def save_audio(audio: np.ndarray) -> str:
    """Write recorded audio to a temporary WAV file and return its path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    print(tmp.name, " name ")
    sf.write(tmp.name, audio, SAMPLE_RATE)
    return tmp.name


def transcribe(audio_path: str) -> str:
    """Transcribe a WAV file with Whisper and return stripped text."""
    print("Transcribing...")
    result = load_model().transcribe(audio_path, fp16=False)
    return result["text"].strip()
