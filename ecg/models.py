import torch
from torch import nn


class BeatCNN(nn.Module):
    """1D CNN over the beat window. With n_rr > 0 it's the hybrid: RR features join before the head.

    pool_bins > 1 keeps coarse position, needed when the input holds neighbouring beats too:
    with global pooling the network can't tell which beat it is classifying.
    """

    def __init__(self, n_rr=0, n_classes=4, pool_bins=1, in_channels=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(pool_bins), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * pool_bins + n_rr, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_classes),
        )

    def forward(self, wave, rr):
        """wave: (n, channels, length)."""
        x = self.conv(wave)
        return self.head(torch.cat([x, rr], dim=1))
