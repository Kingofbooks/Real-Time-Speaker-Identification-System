# Real-Time Speaker Identification System

A real-time speaker identification system that recognizes **who is speaking** from microphone input using **digital signal processing (DSP)** and **machine learning**.

This project combines classical audio analysis techniques (STFT, spectrograms, MFCCs) with a supervised ML classifier to perform **live speaker identification with confidence scores**.

---

##  Project Overview

The goal of this project is to build a complete end-to-end audio intelligence pipeline:

- Capture live audio from a microphone
- Analyze speech using time–frequency representations
- Extract robust speaker-specific features (MFCCs)
- Train and validate a machine learning classifier
- Perform **real-time speaker identification**

The system works reliably across different speaking styles, including **normal speech, loud speech, and whispering**.

---

## Demo

### Live Speaker Identification (Terminal Output)

![Live Prediction]
<img width="1920" height="1080" alt="Image" src="https://github.com/user-attachments/assets/c25589c1-0fbb-40ec-8447-5da1f1548337" />

The system continuously listens to short audio segments and outputs:
- Predicted speaker
- Confidence score

---

## System Pipeline
Microphone Input
→ Framing & Windowing
→ Short-Time Fourier Transform (STFT)
→ Spectrogram
→ MFCC Feature Extraction
→ Feature Normalization
→ Machine Learning Classifier
→ Speaker Prediction + Confidence


---

## Signal Processing & Visualization

### Spectrogram Comparison (Whisper vs Loud Speech)

![Spectrogram Comparison]
<img width="1920" height="1080" alt="Image" src="https://github.com/user-attachments/assets/914de2f1-5ff1-47b3-86f2-9fcdd50f95d9" />

**Observation:**
- Loud speech shows strong harmonic structure
- Whispered speech appears noise-like but preserves formant patterns
- Stable spectral characteristics enable speaker identification

---

## Key Features

- Real-time microphone-based speaker identification
- Robust to volume and speaking-style variations
- Uses MFCC features derived from STFT/spectrogram analysis
- High-confidence predictions with probability scores
- Clean modular pipeline (DSP + ML)
- Cross-validated with 100% accuracy on collected dataset

---

## Dataset & Training

- Custom-recorded dataset (2–4 second WAV clips)
- Two speakers:
  - Speaker 0: Aryan
  - Speaker 1: Other speaker (external source)
- Sample rate: **16 kHz**
- Features: **13 MFCC coefficients**
- Classifier: Logistic Regression
- Cross-validation accuracy: **100%**
- Robust confidence margins (not random guessing)

![Dataset & Training]
<img width="1920" height="907" alt="Image" src="https://github.com/user-attachments/assets/d494cc82-ebe8-4280-ba53-5ae557c76e8b" />

---

## Technologies Used

- **Python**
- **NumPy / SciPy**
- **Librosa** (audio feature extraction)
- **scikit-learn** (machine learning)
- **sounddevice** (real-time audio input)
- **Matplotlib** (visualization)

---

## How to Run
### Install dependencies
pip install numpy librosa scikit-learn sounddevice joblib matplotlib
Run live speaker identification
python live_predict.py

## Requirements

Microphone access
16 kHz audio input
Python 3.8 or higher

---


## Results & Observations

- The model accurately distinguishes speakers in real time
- Performance remains stable across different loudness levels
- Whispered speech shows weaker harmonic structure but remains identifiable
- MFCC features effectively capture speaker-specific spectral patterns

---

## Limitations

- Currently supports a limited number of speakers
- Performance depends on recording conditions
- Background noise may affect confidence scores

---

## Future Work

- Add speech-to-text (STT) integration
- Support multiple speakers
- Implement unknown-speaker rejection
- Improve temporal smoothing for live predictions
- Deploy as a web or desktop application

---

## What I Learned

- Practical application of STFT and spectrograms
- Feature engineering for speech signals using MFCCs
- Building robust machine learning pipelines for audio data
- Real-time audio processing and inference
- Bridging signal processing intuition with machine learning

---

## Conclusion
This project demonstrates a complete real-time audio intelligence system built from first principles, combining digital signal processing techniques with machine learning to solve a real-world problem.
