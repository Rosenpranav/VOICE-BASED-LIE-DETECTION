import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

# Path to dataset
DATASET_PATH = "dataset"

# Store features and labels
features = []
labels = []

def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, sr=None)

    # MFCC (most important)
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
    mfcc = np.mean(mfcc.T, axis=0)

    # Chroma
    stft = np.abs(librosa.stft(audio))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sample_rate)
    chroma = np.mean(chroma.T, axis=0)

    # Spectral Contrast
    contrast = librosa.feature.spectral_contrast(S=stft, sr=sample_rate)
    contrast = np.mean(contrast.T, axis=0)

    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(audio)
    zcr = np.mean(zcr)

    return np.hstack([mfcc, chroma, contrast, zcr])


# Loop through dataset
for folder in os.listdir(DATASET_PATH):
    folder_path = os.path.join(DATASET_PATH, folder)

    if os.path.isdir(folder_path):
        for file in tqdm(os.listdir(folder_path)):
            file_path = os.path.join(folder_path, file)

            feature = extract_features(file_path)
            features.append(feature)
            labels.append(folder)

# Convert to DataFrame
X = pd.DataFrame(features)
y = pd.Series(labels)

# Save for later
X.to_csv("features.csv", index=False)
y.to_csv("labels.csv", index=False)

print("Feature extraction completed ✅")
