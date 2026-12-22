"""Ways to run the model. Every backend maps one waveform to class probabilities, before temperature scaling."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from pretrained import load_encoder


ONNX_FILES = {"onnx": "encoder.onnx", "onnx-int8": "encoder.int8.onnx"}
BACKENDS = ["torch", *ONNX_FILES]


class Backend(Protocol):
    def predict_proba(self, wave: torch.Tensor) -> np.ndarray:
        """wave: (1, samples) at 16 kHz -> (n_classes,)"""


class TorchBackend:
    def __init__(self, predictor, encoder: str, device):
        self.predictor = predictor
        predictor._encoder = load_encoder(encoder, device)      # now, not on the first request

    def predict_proba(self, wave: torch.Tensor) -> np.ndarray:
        return self.predictor.predict_proba([wave])[0]


class OnnxBackend:
    """The encoder in ONNX Runtime (made by scripts/export_onnx.py); the small head stays in PyTorch."""

    def __init__(self, predictor, encoder_file: Path, threads: int | None = None):
        import onnxruntime as ort
        from transformers import Wav2Vec2FeatureExtractor
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.predictor = predictor
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(Path(encoder_file).parent)
        self.session = ort.InferenceSession(str(encoder_file), options, providers=["CPUExecutionProvider"])

    def layer_means(self, wave: torch.Tensor) -> np.ndarray:
        inputs = self.feature_extractor(wave[0].numpy(), sampling_rate=16_000, return_tensors="np")["input_values"]
        return self.session.run(None, {"samples": inputs.astype(np.float32)})[0]

    def predict_proba(self, wave: torch.Tensor) -> np.ndarray:
        return self.predictor.predict_proba_from_features(torch.from_numpy(self.layer_means(wave))[None])[0]
