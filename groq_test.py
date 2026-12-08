import os
from dotenv import load_dotenv
from groq import Groq
from transcribe import transcribe,record_audio,save_audio
from speak_test import speak

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
#Groq has already built the class so the  class groq:  def init etc etc is already written in the code built by groq
#we are just calling and creating the object

audio = record_audio()
path = save_audio(audio)
whisper_text = transcribe(path)

response=client.chat.completions.create(
    model="openai/gpt-oss-20b",
    temperature =0.5,
    messages=[
        {"role": "system","content":"You are a helpful voice assistant.Keep the replies slightly brief"},
        {"role":"user","content":whisper_text}
    ]
)
reply=response.choices[0].message.content
print(reply)
speak(reply)