"""Mic -> Whisper -> Groq -> Kokoro speaker loop."""

from __future__ import annotations

import os
import time

from app.llm import chat
from app.stt import load_model, record_audio, save_audio, transcribe
from app.tts import speak


def run_turn() -> None:
    """Record once, print timings, and speak the Groq reply."""
    audio = record_audio()
    path = save_audio(audio)
    try:
        stt_start = time.perf_counter()
        text = transcribe(path)
        print(f"STT: {time.perf_counter() - stt_start:.2f}s")
    finally:
        os.unlink(path)

    print("─── You said ────────────────────────")
    print(f"  {text}")
    print("─────────────────────────────────────\n")

    if not text:
        print("Empty transcript; skipping LLM and TTS.")
        return

    llm_start = time.perf_counter()
    reply = chat(text)
    print(f"LLM: {time.perf_counter() - llm_start:.2f}s")
    print(reply)

    tts_start = time.perf_counter()
    speak(reply)
    print(f"TTS: {time.perf_counter() - tts_start:.2f}s")


def main() -> None:
    """Load Whisper once, then loop until Ctrl+C."""
    load_model()
    while True:
        input("Press ENTER to record... (Ctrl+C to quit)\n")
        run_turn()


if __name__ == "__main__":
    main()
