import torch
import torch.nn as nn

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        return torch.sum(weights * x, dim=1)

class Model(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()

        self.conv1 = nn.Conv1d(input_dim, 128, 3, padding=1)
        self.conv2 = nn.Conv1d(input_dim, 128, 5, padding=2)

        self.lstm = nn.LSTM(256, hidden_dim, batch_first=True)
        self.attn = Attention(hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)

        c1 = self.conv1(x)
        c2 = self.conv2(x)

        x = torch.cat([c1, c2], dim=1)
        x = x.permute(0, 2, 1)

        x, _ = self.lstm(x)
        x = self.attn(x)

        return self.fc(x)