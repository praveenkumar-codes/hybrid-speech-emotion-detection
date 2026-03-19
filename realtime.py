import sounddevice as sd
import torch
import numpy as np
import librosa

from models.model import Model

checkpoint = torch.load("model.pth", map_location='cpu')

model = Model(
    checkpoint["input_dim"],
    128,
    checkpoint["num_classes"]
)

model.load_state_dict(checkpoint["model_state"])
model.eval()

def record_audio(duration=3, sr=22050):
    print("Recording...")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()
    return audio.flatten()

while True:
    audio = record_audio()

    mfcc = librosa.feature.mfcc(y=audio, sr=22050, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=audio, sr=22050)
    mel = librosa.feature.melspectrogram(y=audio, sr=22050)

    features = np.vstack([mfcc, chroma, mel])

    MAX_LEN = 200
    if features.shape[1] < MAX_LEN:
        features = np.pad(features, ((0,0),(0,MAX_LEN-features.shape[1])))
    else:
        features = features[:, :MAX_LEN]

    features = torch.tensor(features.T, dtype=torch.float32).unsqueeze(0)

    output = model(features)
    pred = torch.argmax(output, dim=1)

    print("Prediction:", pred.item())