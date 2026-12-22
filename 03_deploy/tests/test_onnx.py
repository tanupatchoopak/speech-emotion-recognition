import numpy as np
import pytest
import torch
from conftest import tone
from data import as_cached
from pretrained import extract_layer_means

from scripts.export_onnx import export
from service.recognizer import Recognizer, recognizer_from_env


@pytest.fixture(scope="module")
def onnx_dir(tiny_dir):
    export(tiny_dir)
    return tiny_dir


@pytest.mark.parametrize("seconds", [0.5, 2.0, 7.3])
def test_onnx_matches_torch(seconds, onnx_dir, recognizer):
    """Compares the layer means: the tiny model's probabilities hardly differ between clips."""
    noise = torch.randn(1, int(seconds * 16_000), generator=torch.Generator().manual_seed(0))
    wave = as_cached(tone(seconds) + 0.05 * noise)
    onnx = Recognizer(onnx_dir, backend="onnx").backend.layer_means(wave)
    expected = extract_layer_means([wave], *recognizer.backend.predictor._encoder, "cpu")[0].numpy()
    assert expected.std() > 0.01
    assert np.allclose(expected, onnx, atol=1e-4)


def test_int8_returns_probabilities(onnx_dir):
    probs = Recognizer(onnx_dir, backend="onnx-int8").backend.predict_proba(as_cached(tone(2.0)))
    assert probs.shape == (8,) and probs.sum() == pytest.approx(1, abs=1e-4)


def test_int8_is_smaller(onnx_dir):
    sizes = {p.name: p.stat().st_size for p in (onnx_dir / "onnx").iterdir()}
    assert sizes["encoder.int8.onnx"] < sizes["encoder.onnx"]


def test_onnx_does_not_load_the_torch_encoder(onnx_dir, monkeypatch):
    monkeypatch.setattr("service.backends.load_encoder", lambda *a: pytest.fail("loaded the PyTorch encoder"))
    Recognizer(onnx_dir, backend="onnx")


def test_backend_from_env(monkeypatch, onnx_dir):
    monkeypatch.setenv("MODEL_DIR", str(onnx_dir))
    monkeypatch.setenv("BACKEND", "onnx")
    assert type(recognizer_from_env().backend).__name__ == "OnnxBackend"


def test_unknown_backend(monkeypatch, tiny_dir):
    monkeypatch.setenv("MODEL_DIR", str(tiny_dir))
    monkeypatch.setenv("BACKEND", "fast")
    with pytest.raises(ValueError, match="torch, onnx, onnx-int8"):
        recognizer_from_env()


def test_layer_means_are_real_not_constant(onnx_dir, recognizer):
    """The export must keep the time axis dynamic: different clips give different results."""
    onnx = Recognizer(onnx_dir, backend="onnx").backend
    a, b = (onnx.predict_proba(as_cached(w)) for w in (tone(1.0), torch.flip(tone(3.0), [1]) * 0.1 + 0.05))
    assert not np.allclose(a, b, atol=1e-6)
