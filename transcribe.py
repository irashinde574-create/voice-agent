import sounddevice as sd
import soundfile as sf
import numpy as np
import whisper
import tempfile
import os

# ── CONFIG ────────────────────────────────────────────────
SAMPLE_RATE = 16000  # Whisper expects 16kHz
DURATION = 10 # seconds to record
MODEL_SIZE = "small"  # start with base

# ── STEP 1: Load Whisper model ────────────────────────────
print("Loading Whisper model... (first time downloads it)")
model = whisper.load_model(MODEL_SIZE)
print("Model ready!\n")


# ── STEP 2: Record from mic ───────────────────────────────
def record_audio():
    print(f"Recording for {DURATION} seconds... SPEAK NOW!")
    audio = sd.rec(
        frames=DURATION * SAMPLE_RATE,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device =1
    )
    sd.wait()  # wait until recording is done
    print("Recording done.\n")
    return audio


# ── STEP 3: Save audio to temp file ──────────────────────
def save_audio(audio):
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    print(tmp.name," name ")
    sf.write(tmp.name, audio, SAMPLE_RATE)
    return tmp.name


# ── STEP 4: Transcribe with Whisper ──────────────────────
def transcribe(audio_path):
    print("Transcribing...")
    result = model.transcribe(audio_path, fp16=False)
    return result["text"].strip()


# ── MAIN LOOP ─────────────────────────────────────────────
if __name__=="__main__":
    while True:
        input("Press ENTER to record... (Ctrl+C to quit)\n")

        audio = record_audio()
        path = save_audio(audio)
        text = transcribe(path)
        os.unlink(path)  # delete temp file

        print("─── You said ────────────────────────")
        print(f"  {text}")
        print("─────────────────────────────────────\n")