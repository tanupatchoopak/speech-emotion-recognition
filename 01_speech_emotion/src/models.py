"""Models for speech emotion recognition."""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Sequential):
    """(conv 3x3 -> BatchNorm -> ReLU) x 2 -> max-pool -> dropout. Halves frequency and time."""

    def __init__(self, c_in: int, c_out: int, dropout: float = 0.1):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(dropout),
        )


class EmotionCNN(nn.Module):
    """CNN over a log-mel spectrogram.

    input  (batch, 1, n_mels, frames)
    blocks (batch, C, n_mels/16, frames/16)
    pool   average over frequency, then mean + max over time -> (batch, 2C)
    head   2C -> 128 -> n_classes logits

    Pooling over time makes the model work for any clip length.
    """

    def __init__(self, n_classes: int = 8, channels=(32, 64, 128, 128),
                 block_dropout: float = 0.1, head_dropout: float = 0.3):
        super().__init__()
        blocks, c_in = [], 1
        for c in channels:
            blocks.append(ConvBlock(c_in, c, block_dropout))
            c_in = c
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(2 * c_in, 128), nn.ReLU(inplace=True), nn.Dropout(head_dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)                              # (B, C, F', T')
        x = x.mean(dim=2)                                 # (B, C, T')
        x = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)  # (B, 2C)
        return self.head(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
