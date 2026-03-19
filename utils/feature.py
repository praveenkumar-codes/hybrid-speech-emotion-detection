import librosa
import numpy as np

MAX_LEN = 200

def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=22050)

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    mel = librosa.feature.melspectrogram(y=audio, sr=sr)

    features = np.vstack([mfcc, chroma, mel])

    if features.shape[1] < MAX_LEN:
        features = np.pad(features, ((0,0),(0,MAX_LEN - features.shape[1])))
    else:
        features = features[:, :MAX_LEN]

    return features.T