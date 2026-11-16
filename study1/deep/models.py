"""Small FMG-only networks. Inputs are (batch, time, channels)."""
import torch
from torch import nn
from torch.nn import functional as F


class CycleCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(8, 16, 7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(16, 24, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(24, 24, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
        )
        self.readout = nn.Sequential(nn.Dropout(0.15), nn.Linear(96, classes))

    def forward(self, x):
        return self.readout(self.features(x.transpose(1, 2)))


class CausalTCN(nn.Module):
    """Endpoint TCN, using dilated two-tap convolutions in decreasing lag order.

    Left-pad to 64 samples and apply valid layers with lags 32, 16, 8, 4, 2, 1.
    Each layer halves temporal length. Splitting and concatenating the halves
    applies the same two-tap kernel at every valid position, without computing
    intermediate positions that cannot affect the endpoint.
    """
    receptive_field = 64

    def __init__(self, classes):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(2 * width, 12) for width in [8] + [12] * 5)
        self.readout = nn.Sequential(nn.Dropout(0.1), nn.Linear(12, classes))

    def forward(self, x):
        missing = self.receptive_field - x.shape[1]
        if missing < 0 or x.shape[1] < 1:
            raise ValueError("TCN expects 1 to 64 samples ending at the prediction time")
        x = F.pad(x, (0, 0, missing, 0))
        for layer in self.layers:
            half = x.shape[1] // 2
            x = F.relu(layer(torch.cat((x[:, :half], x[:, half:]), dim=-1)))
        return self.readout(x[:, 0])
