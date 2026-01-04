import joblib
import numpy as np
import librosa

# Load model and scaler
model = joblib.load("speaker_model.pkl")
scaler = joblib.load("scaler.pkl")

def extract_mfcc(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=16000)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=1024,
        hop_length=512
    )

    return np.mean(mfcc, axis=1)

# ---- TEST FILE ----
# wav_path = "E:\\JAVERS\\SOUND\\sound_files\\TEST01.wav"
# wav_path="E:\\JAVERS\\SOUND\\sound_files\\aryan_wisper.wav"  
wav_path="E:\\JAVERS\\SOUND\\sound_files\\test02.wav"

mfcc = extract_mfcc(wav_path)
mfcc = scaler.transform([mfcc])

prediction = model.predict(mfcc)[0]
probability = model.predict_proba(mfcc)[0]

labels = ["ARYAN", "OTHERS"]

print("Prediction:", labels[prediction])
print("Confidence:", probability[prediction])
