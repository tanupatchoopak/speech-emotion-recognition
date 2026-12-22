"""A tiny random model with the same files as the real one, for tests and the container smoke test.

Its predictions are meaningless. Usage: python tests/tiny_model.py OUT_DIR [--encoder-path PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import service  # noqa: E402,F401  (makes the src/ modules importable)
from data import EMOTIONS, SR  # noqa: E402
from pretrained import LayerWeightedHead  # noqa: E402

HIDDEN, LAYERS = 32, 2


def write_tiny_model(out: Path, encoder_path: str | None = None) -> Path:
    """`encoder_path` is the encoder folder as the service will see it (for example inside a container)."""
    out = Path(out).resolve()
    (out / "results").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    config = Wav2Vec2Config(hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=2, intermediate_size=64,
                            conv_dim=(16,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4)
    Wav2Vec2Model(config).save_pretrained(out / "encoder")
    Wav2Vec2FeatureExtractor(sampling_rate=SR, do_normalize=True).save_pretrained(out / "encoder")

    head_kwargs = {"n_layers": LAYERS + 1, "dim": HIDDEN, "n_classes": len(EMOTIONS), "dropout": 0.3}
    torch.save({"state_dict": LayerWeightedHead(**head_kwargs).state_dict(),
                "model_name": encoder_path or str(out / "encoder"), "head_kwargs": head_kwargs,
                "feat_mean": torch.zeros(LAYERS + 1, HIDDEN), "feat_std": torch.ones(LAYERS + 1, HIDDEN)},
               out / "results" / "wav2vec2-base_improved_head.pt")
    (out / "results" / "final_model.json").write_text(
        json.dumps({"model": "wav2vec2 head improved", "temperature": 0.8}))
    (out / "config.json").write_text(json.dumps(
        {"sr": SR, "n_fft": 1024, "hop_length": 256, "n_mels": 64, "max_seconds": 3.0, "n_samples": 3 * SR,
         "mean": 0.0, "std": 1.0, "emotions": EMOTIONS}))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--encoder-path")
    args = parser.parse_args()
    print(write_tiny_model(args.out, args.encoder_path))
