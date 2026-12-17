"""Batch-level augmentation for normalised log-mel spectrograms (applied on the GPU, training only)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio


class SpecAugment(nn.Module):
    """SpecAugment (Park et al., 2019) plus a random gain.

    - Frequency masking: blank `n_freq` bands of up to `freq_mask` mel bins
    - Time masking:      blank `n_time` stretches of up to `time_mask` frames
    - Random gain:       shift the whole clip by up to ±`gain_db` dB (louder/quieter recording)

    Input is (batch, 1, n_mels, frames), already normalised, so a masked value of 0 equals the dataset mean.
    Each clip in the batch gets its own random masks.
    """

    def __init__(self, freq_mask: int = 8, time_mask: int = 20, n_freq: int = 2, n_time: int = 2,
                 gain_db: float = 6.0, std_db: float = 1.0):
        super().__init__()
        self.freq = torchaudio.transforms.FrequencyMasking(freq_mask, iid_masks=True)
        self.time = torchaudio.transforms.TimeMasking(time_mask, iid_masks=True)
        self.n_freq, self.n_time = n_freq, n_time
        self.gain = gain_db / std_db        # in normalised units

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gain:
            x = x + (torch.rand(x.shape[0], 1, 1, 1, device=x.device) * 2 - 1) * self.gain
        for _ in range(self.n_freq):
            x = self.freq(x)
        for _ in range(self.n_time):
            x = self.time(x)
        return x


def class_weights(labels, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights, scaled so a perfectly balanced dataset gets weight 1 for every class."""
    counts = torch.bincount(torch.tensor(labels), minlength=n_classes).float()   # tensor() copies
    return counts.sum() / (n_classes * counts.clamp(min=1))
