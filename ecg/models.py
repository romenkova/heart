import torch
from torch import nn


class BeatCNN(nn.Module):
    """1D CNN over the beat window. With n_rr > 0 it's the hybrid: RR features join before the head."""

    def __init__(self, n_rr=0, n_classes=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(64 + n_rr, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_classes),
        )

    def forward(self, wave, rr):
        x = self.conv(wave.unsqueeze(1)).squeeze(-1)
        return self.head(torch.cat([x, rr], dim=1))
