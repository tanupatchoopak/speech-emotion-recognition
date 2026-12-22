"""Export the wav2vec2 encoder to ONNX, plus an int8 version, into MODEL_DIR/onnx.

    python scripts/export_onnx.py MODEL_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.recognizer import Recognizer  # noqa: E402


class LayerMeans(torch.nn.Module):
    """(1, samples) -> (layers + 1, dim), as in pretrained.extract_layer_means."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, samples):
        hidden = self.encoder(samples, output_hidden_states=True).hidden_states
        return torch.stack([h[0].mean(dim=0) for h in hidden])


def export_encoder(encoder, out: Path) -> Path:
    example = torch.randn(1, 32_000)
    torch.onnx.export(LayerMeans(encoder).eval(), (example,), str(out), input_names=["samples"],
                      output_names=["layer_means"], dynamo=True, external_data=False, verbose=False,
                      dynamic_shapes={"samples": {1: torch.export.Dim("n", min=8_000, max=480_000)}})
    return out


def quantize(src: Path, out: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    # MatMul only: ONNX Runtime has no fast int8 path for the convolutional feature encoder
    quantize_dynamic(src, out, op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8)
    return out


def export(model_dir: Path) -> Path:
    out = Path(model_dir) / "onnx"
    out.mkdir(exist_ok=True)
    feature_extractor, encoder = Recognizer(model_dir).backend.predictor._encoder
    feature_extractor.save_pretrained(out)
    quantize(export_encoder(encoder, out / "encoder.onnx"), out / "encoder.int8.onnx")
    return out


if __name__ == "__main__":
    folder = export(Path(sys.argv[1]))
    for f in sorted(folder.glob("*.onnx")):
        print(f"{f.name}: {f.stat().st_size / 1e6:.0f} MB")
