"""The one prediction pipeline shared by the API and the demo."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from data import EMOTIONS, SR
from predictors import apply_temperature, load_final

from .audio import load_speech
from .backends import BACKENDS, ONNX_FILES, Backend, OnnxBackend, TorchBackend

LOW_CONFIDENCE = 0.4
MODEL_FILES = ["config.json", "results/final_model.json", "results/wav2vec2-base_improved_head.pt"]
# Encoders downloaded from the Hugging Face Hub are pinned to one commit.
ENCODER_REVISIONS = {"facebook/wav2vec2-base": "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8"}


@dataclass(frozen=True)
class Prediction:
    emotion: str
    confidence: float
    low_confidence: bool
    probabilities: dict[str, float]
    speech_seconds: float


def resolve_encoder(name: str) -> str:
    """A local folder is used as it is; a Hub name is downloaded at its pinned revision."""
    if name not in ENCODER_REVISIONS:
        return name
    from huggingface_hub import snapshot_download
    return snapshot_download(name, revision=ENCODER_REVISIONS[name], allow_patterns=["*.json", "pytorch_model.bin"])


class Recognizer:
    def __init__(self, model_dir: Path, *, device="cpu", encoder: str | Path | None = None,
                 model_version: str = "local", backend: str = "torch", threads: int | None = None):
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}, expected one of: {', '.join(BACKENDS)}")
        model_dir, device = Path(model_dir), torch.device(device)
        self.model_version = model_version
        config = json.loads((model_dir / "config.json").read_text())
        predictor, final = load_final(model_dir / "results", config, device)
        self.temperature = final["temperature"]
        self.backend: Backend
        if backend == "torch":
            self.backend = TorchBackend(predictor, str(encoder or resolve_encoder(predictor.model_name)), device)
        else:
            self.backend = OnnxBackend(predictor, model_dir / "onnx" / ONNX_FILES[backend], threads)

    def predict_wave(self, wave: torch.Tensor) -> Prediction:
        """`wave` must come from `load_speech`."""
        probs = apply_temperature(self.backend.predict_proba(wave)[None], self.temperature)[0]
        by_emotion = {e: float(p) for e, p in zip(EMOTIONS, probs)}
        top = max(by_emotion, key=by_emotion.get)
        return Prediction(top, by_emotion[top], by_emotion[top] < LOW_CONFIDENCE, by_emotion, wave.shape[-1] / SR)

    def predict_file(self, path: Path) -> Prediction:
        return self.predict_wave(load_speech(path))


def recognizer_from_env(device="cpu") -> Recognizer:
    """MODEL_DIR (a local folder), or MODEL_REPO and MODEL_REVISION (a Hugging Face model repo and commit).
    BACKEND: torch (default), onnx or onnx-int8."""
    backend = os.environ.get("BACKEND", "torch")
    if model_dir := os.environ.get("MODEL_DIR"):
        return Recognizer(Path(model_dir), device=device, backend=backend)
    repo, revision = os.environ.get("MODEL_REPO"), os.environ.get("MODEL_REVISION")
    if not repo:
        raise RuntimeError("set MODEL_DIR, or MODEL_REPO and MODEL_REVISION")
    if not revision:
        raise RuntimeError("MODEL_REPO needs MODEL_REVISION (a commit hash), so the model cannot change unnoticed")
    from huggingface_hub import snapshot_download
    folder = snapshot_download(repo, revision=revision, allow_patterns=[
        *MODEL_FILES, *([] if backend == "torch" else ["onnx/*"])])
    return Recognizer(Path(folder), device=device, model_version=revision, backend=backend)
