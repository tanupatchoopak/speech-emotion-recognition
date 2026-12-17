"""Load every trained model behind one interface: waveforms in, class probabilities out.

Used by the evaluation (step 8), the own-recordings analysis (step 9) and the demo (step 10).
Every predictor takes a list of (1, samples) waveforms at 16 kHz, already silence-trimmed
(as produced by data.cache_waveforms or data.trim_silence(data.load_audio(path))).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF

from data import LogMel, fix_length
from models import EmotionCNN
from pretrained import LayerWeightedHead, extract_layer_means, load_encoder


class BaselinePredictor:
    """Step 4: MFCC statistics + Logistic Regression (scikit-learn pipeline saved with joblib)."""

    def __init__(self, path: Path, config: dict):
        import joblib
        self.model = joblib.load(path)
        self.mfcc = torchaudio.transforms.MFCC(
            sample_rate=config["sr"], n_mfcc=40,
            melkwargs=dict(n_fft=config["n_fft"], hop_length=config["hop_length"], n_mels=config["n_mels"]))

    @torch.no_grad()
    def features(self, waves) -> np.ndarray:
        rows = []
        for w in waves:
            m = self.mfcc(w)[0]
            d = AF.compute_deltas(m)
            rows.append(torch.cat([m.mean(1), m.std(1), d.mean(1), d.std(1)]).numpy())
        return np.stack(rows)

    def predict_proba(self, waves) -> np.ndarray:
        return self.model.predict_proba(self.features(waves))


class CNNPredictor:
    """Steps 5/7: EmotionCNN on normalised log-mel spectrograms (centre crop/pad to the training length)."""

    def __init__(self, path: Path, device, batch_size: int = 64):
        ckpt = torch.load(path, map_location="cpu")
        cfg = ckpt["config"]
        self.model = EmotionCNN(**ckpt["model_kwargs"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()
        self.logmel = LogMel(cfg["sr"], cfg["n_fft"], cfg["hop_length"], cfg["n_mels"])
        self.n_samples, self.mean, self.std = cfg["n_samples"], cfg["mean"], cfg["std"]
        self.device, self.batch_size = device, batch_size

    @torch.no_grad()
    def predict_proba(self, waves) -> np.ndarray:
        out = []
        for i in range(0, len(waves), self.batch_size):
            x = torch.stack([(self.logmel(fix_length(w, self.n_samples, "center")) - self.mean) / self.std
                             for w in waves[i:i + self.batch_size]])
            out.append(self.model(x.to(self.device)).softmax(1).cpu())
        return torch.cat(out).numpy()


class HeadPredictor:
    """Steps 6/7: frozen encoder + LayerWeightedHead.

    Pass precomputed layer-mean features to `predict_proba_from_features` to skip the encoder;
    `predict_proba` loads the encoder on first use (about 360 MB download for wav2vec2-base).
    """

    def __init__(self, path: Path, device):
        ckpt = torch.load(path, map_location="cpu")
        self.model_name = ckpt["model_name"]
        self.head = LayerWeightedHead(**ckpt["head_kwargs"])
        self.head.load_state_dict(ckpt["state_dict"])
        self.head.to(device).eval()
        self.mu, self.sd = ckpt["feat_mean"], ckpt["feat_std"]
        self.device = device
        self._encoder = None

    @torch.no_grad()
    def predict_proba_from_features(self, feats: torch.Tensor) -> np.ndarray:
        x = ((feats - self.mu) / self.sd).to(self.device)
        return self.head(x).softmax(1).cpu().numpy()

    def predict_proba(self, waves) -> np.ndarray:
        if self._encoder is None:
            self._encoder = load_encoder(self.model_name, self.device)
        feats = extract_layer_means(waves, *self._encoder, self.device)
        return self.predict_proba_from_features(feats)


# file name in results/ -> (display name, predictor class)
MODEL_FILES = {
    "baseline_logreg.joblib": ("MFCC + LogReg", "baseline"),
    "cnn_best.pt": ("CNN", "cnn"),
    "cnn_improved.pt": ("CNN improved", "cnn"),
    "wav2vec2-base_head.pt": ("wav2vec2 head", "head"),
    "wav2vec2-base_improved_head.pt": ("wav2vec2 head improved", "head"),
}


def load_all(res_dir: Path, config: dict, device) -> dict:
    """Every saved model that exists in `res_dir`, keyed by display name."""
    res_dir = Path(res_dir)
    predictors = {}
    for file, (name, kind) in MODEL_FILES.items():
        path = res_dir / file
        if not path.exists():
            print(f"not found, skipped: {file}")
            continue
        if kind == "baseline":
            predictors[name] = BaselinePredictor(path, config)
        elif kind == "cnn":
            predictors[name] = CNNPredictor(path, device)
        else:
            predictors[name] = HeadPredictor(path, device)
    return predictors


def load_final(res_dir: Path, config: dict, device):
    """The model chosen in step 8 (results/final_model.json) and its calibration temperature."""
    res_dir = Path(res_dir)
    final = json.loads((res_dir / "final_model.json").read_text())
    file = next(f for f, (name, _) in MODEL_FILES.items() if name == final["model"])
    predictor = load_one(res_dir / file, config, device)
    return predictor, final


def load_one(path: Path, config: dict, device):
    kind = MODEL_FILES[Path(path).name][1]
    if kind == "baseline":
        return BaselinePredictor(path, config)
    if kind == "cnn":
        return CNNPredictor(path, device)
    return HeadPredictor(path, device)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Re-scale probabilities as softmax(log(p) / T). T > 1 makes the model less confident."""
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)
