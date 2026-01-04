import sounddevice as sd
import numpy as np
import librosa
import joblib
import time

# Load model & scaler
model = joblib.load("speaker_model.pkl")
scaler = joblib.load("scaler.pkl")

labels = ["ARYAN", "OTHERS"]

fs = 16000
duration = 1.5

def extract_mfcc_from_audio(audio, sr=16000):
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13,
        n_fft=1024,
        hop_length=512
    )
    return np.mean(mfcc, axis=1)

print("🎤 Live speaker identification started (Ctrl+C to stop)")

try:
    while True:
        print("\nListening...")
        
        audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
        sd.wait()
        audio = audio.flatten()

        mfcc = extract_mfcc_from_audio(audio)
        mfcc = scaler.transform([mfcc])

        probs = model.predict_proba(mfcc)[0]
        pred = np.argmax(probs)

        print(f"Speaker: {labels[pred]} | Confidence: {probs[pred]:.2f}")

        time.sleep(0.3)

except KeyboardInterrupt:
    print("\n🛑 Stopped live speaker identification.")
