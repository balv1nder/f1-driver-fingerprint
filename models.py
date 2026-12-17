"""The three neural networks: 1D ResNet (CNN), bidirectional LSTM and a small Transformer."""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, k):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Conv1d(c_out, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Conv1d(c_out, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out))
        self.skip = nn.Sequential(nn.Conv1d(c_in, c_out, 1), nn.BatchNorm1d(c_out)) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class CNN(nn.Module):
    """1D ResNet for time-series classification (Wang et al., 2017), with global average pooling."""
    def __init__(self, n_in, n_classes, width=64, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(ResBlock(n_in, width, 7), ResBlock(width, 2 * width, 5),
                                      ResBlock(2 * width, 2 * width, 3))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, n_classes))

    def forward(self, x):                      # x: [B, C, L]
        return self.head(self.features(x).mean(dim=2))


class LSTM(nn.Module):
    """Bidirectional 2-layer LSTM; a stride-2 convolution first halves the sequence to speed it up."""
    def __init__(self, n_in, n_classes, hidden=128, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(n_in, 64, 5, stride=2, padding=2), nn.BatchNorm1d(64), nn.ReLU())
        self.lstm = nn.LSTM(64, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, n_classes))

    def forward(self, x):
        h, _ = self.lstm(self.stem(x).transpose(1, 2))   # [B, L/2, 2H]
        return self.head(torch.cat([h.mean(1), h.max(1).values], dim=1))


class Transformer(nn.Module):
    """Small Transformer encoder over patches of the lap (like a 1D ViT)."""
    def __init__(self, n_in, n_classes, L=300, patch=10, d=64, layers=3, heads=4, dropout=0.2):
        super().__init__()
        self.patch = nn.Conv1d(n_in, d, patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, L // patch, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_classes))

    def forward(self, x):
        z = self.patch(x).transpose(1, 2) + self.pos
        return self.head(self.encoder(z).mean(1))


def build(name, n_in, n_classes, L):
    return {"cnn": lambda: CNN(n_in, n_classes), "lstm": lambda: LSTM(n_in, n_classes),
            "transformer": lambda: Transformer(n_in, n_classes, L=L)}[name]()
