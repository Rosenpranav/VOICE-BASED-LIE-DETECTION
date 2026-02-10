import librosa
import numpy as np
import joblib

# Load model
model = joblib.load("stress_model.pkl")
le = joblib.load("label_encoder.pkl")

def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, sr=None)

    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
    mfcc = np.mean(mfcc.T, axis=0)

    stft = np.abs(librosa.stft(audio))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sample_rate)
    chroma = np.mean(chroma.T, axis=0)

    contrast = librosa.feature.spectral_contrast(S=stft, sr=sample_rate)
    contrast = np.mean(contrast.T, axis=0)

    zcr = np.mean(librosa.feature.zero_crossing_rate(audio))

    return np.hstack([mfcc, chroma, contrast, zcr])

# Change this to your test file
file_path = "test.wav"

features = extract_features(file_path)
features = features.reshape(1, -1)

prediction = model.predict(features)
emotion = le.inverse_transform(prediction)

print("Predicted Emotion:", emotion[0])
