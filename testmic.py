import sounddevice as sd
import numpy as np

audio = sd.rec(16000 * 3, samplerate=16000, channels=1, dtype='float32', device=1)
print('Speak now for 3 seconds...')
sd.wait()
print('Max amplitude:', np.max(np.abs(audio)))