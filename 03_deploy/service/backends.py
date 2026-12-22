"""Ways to run the model. Every backend maps one waveform to class probabilities, before temperature scaling."""
from __future__ import annotations

from typing import Protocol

import numpy as np
import torch
from pretrained import load_encoder


class Backend(Protocol):
    def predict_proba(self, wave: torch.Tensor) -> np.ndarray:
        """wave: (1, samples) at 16 kHz -> (n_classes,)"""


class TorchBackend:
    def __init__(self, predictor, encoder: str, device):
        self.predictor = predictor
        predictor._encoder = load_encoder(encoder, device)      # now, not on the first request

    def predict_proba(self, wave: torch.Tensor) -> np.ndarray:
        return self.predictor.predict_proba([wave])[0]
