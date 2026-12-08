import sounddevice as sd
from kokoro import KPipeline

pipeline = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M')

def speak(text):
    generator = pipeline(text, voice='bm_george', speed=1.0)
    for _, _, audio in generator:
        sd.play(audio, samplerate=24000)
        sd.wait()

if __name__ == "__main__":
    speak("Sup! I am your voice assistant.")