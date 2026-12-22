import pytest
import torch
from app import EmotionRecognizer
from data import EMOTIONS

from service.recognizer import recognizer_from_env


def test_same_probabilities_as_demo(recognizer, tiny_dir, wav_2s):
    old, _, _ = EmotionRecognizer(tiny_dir, torch.device("cpu")).predict(wav_2s, normalize_loudness=False)
    new = recognizer.predict_file(wav_2s).probabilities
    assert list(new) == EMOTIONS
    assert all(abs(new[e] - old[e]) < 1e-5 for e in EMOTIONS)


def test_prediction_is_consistent(recognizer, wav_2s):
    p = recognizer.predict_file(wav_2s)
    assert p.confidence == max(p.probabilities.values()) == p.probabilities[p.emotion]
    assert sum(p.probabilities.values()) == pytest.approx(1)
    assert p.low_confidence == (p.confidence < 0.4)
    assert p.speech_seconds == pytest.approx(2.0, abs=0.1)


def test_encoder_loaded_at_startup(recognizer):
    assert recognizer.backend.predictor._encoder is not None


def test_from_env_uses_model_dir(monkeypatch, tiny_dir):
    monkeypatch.setenv("MODEL_DIR", str(tiny_dir))
    assert recognizer_from_env().model_version == "local"


def test_from_env_requires_revision(monkeypatch):
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.delenv("MODEL_REVISION", raising=False)
    monkeypatch.setenv("MODEL_REPO", "x/y")
    with pytest.raises(RuntimeError, match="MODEL_REVISION"):
        recognizer_from_env()


def test_from_env_requires_a_model(monkeypatch):
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.delenv("MODEL_REPO", raising=False)
    with pytest.raises(RuntimeError, match="MODEL_DIR"):
        recognizer_from_env()
