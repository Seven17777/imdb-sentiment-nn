"""Small feedforward neural network over TF-IDF document features."""
from torch import nn


class SentimentNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, features):
        return self.layers(features)
