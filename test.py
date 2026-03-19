import torch
from models.model import Model
from utils.feature import extract_features

# 🔥 Correct values
input_dim = 180
num_classes = 4

# Load model
model = Model(input_dim, 128, num_classes)
model.load_state_dict(torch.load("model.pth", map_location='cpu'))
model.eval()

# Test file
file = "test.wav"

features = extract_features(file)
features = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

output = model(features)
pred = torch.argmax(output, dim=1)

print("Prediction:", pred.item())