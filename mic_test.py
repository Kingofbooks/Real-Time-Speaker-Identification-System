import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav

fs = 16000
duration = 5  # seconds

print("Recording...")
audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
sd.wait()
print("Done.")

audio = audio.flatten()
wav.write("mic_test.wav", fs, audio)

print("Saved mic_test.wav")
