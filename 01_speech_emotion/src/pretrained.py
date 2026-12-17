"""Frozen self-supervised speech encoders (wav2vec2, WavLM, HuBERT) as feature extractors.

The encoder is never trained. Every clip is run through it once; the hidden states of every layer are
averaged over time and cached. Only a small head on top of these vectors is trained.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn


def load_encoder(name: str, device):
    """Load a pretrained encoder and its feature extractor from the Hugging Face hub."""
    from transformers import AutoFeatureExtractor, AutoModel
    feature_extractor = AutoFeatureExtractor.from_pretrained(name)
    encoder = AutoModel.from_pretrained(name).to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)          # frozen: no gradients, no updates
    return feature_extractor, encoder


@torch.no_grad()
def extract_layer_means(waves, feature_extractor, encoder, device, sr: int = 16_000) -> torch.Tensor:
    """Mean-pooled hidden states of every layer for every clip.

    waves: list of (1, samples) tensors at `sr`
    returns (n_clips, n_layers + 1, hidden_dim); index 0 is the CNN feature encoder output.
    """
    out = []
    t0 = time.time()
    for i, w in enumerate(waves):
        inputs = feature_extractor(w[0].numpy(), sampling_rate=sr, return_tensors="pt")
        hidden = encoder(inputs["input_values"].to(device), output_hidden_states=True).hidden_states
        out.append(torch.stack([h[0].mean(dim=0) for h in hidden]).cpu())   # (layers, dim)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(waves)} clips, {time.time() - t0:.0f} s")
    return torch.stack(out)


def cached_layer_means(waves, paths, name: str, cache_file: Path, device) -> torch.Tensor:
    """extract_layer_means with a cache on disk, keyed by the model name, the file list and the
    content of every file (so a re-recorded clip with the same name is extracted again)."""
    from data import cache_matches, file_fingerprints
    cache_file = Path(cache_file)
    paths = [str(p) for p in paths]
    prints = file_fingerprints(paths)
    if cache_file.exists():
        saved = torch.load(cache_file)
        if saved["model"] == name and cache_matches(saved, cache_file, paths, prints):
            return saved["features"]
        print("feature cache does not match the files, re-extracting")
    feature_extractor, encoder = load_encoder(name, device)
    feats = extract_layer_means(waves, feature_extractor, encoder, device)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"paths": paths, "fingerprints": prints, "model": name, "features": feats}, cache_file)
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return feats


class LayerWeightedHead(nn.Module):
    """Learned softmax-weighted sum over encoder layers, then a small MLP classifier.

    input  (batch, n_layers, dim)
    The layer weights show which layers the head found most useful for emotion.
    """

    def __init__(self, n_layers: int, dim: int, n_classes: int = 8,
                 hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))   # start with equal weights
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
            nn.Linear(dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def layer_weights(self) -> torch.Tensor:
        return self.layer_logits.softmax(dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = (self.layer_weights()[None, :, None] * x).sum(dim=1)   # (batch, dim)
        return self.net(pooled)
