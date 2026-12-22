import importlib.util
from pathlib import Path

import gradio as gr
import pytest

APP = Path(__file__).resolve().parents[1] / "space" / "app.py"


@pytest.fixture(scope="module")
def space(tiny_dir):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MODEL_DIR", str(tiny_dir))
        spec = importlib.util.spec_from_file_location("space_app", APP)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def failing(error):
    def infer(wave):
        raise error
    return infer


def test_no_clip(space):
    assert space.recognise(None) == ({}, "Record or upload a clip first.")


def test_result(space, wav_2s):
    probs, text = space.recognise(str(wav_2s))
    assert len(probs) == 8 and "Prediction" in text


def test_low_confidence_is_pointed_out(space, wav_2s):      # the tiny model is always unsure
    assert "unsure" in space.recognise(str(wav_2s))[1]


def test_audio_error_is_text(space, silent_2s):
    probs, text = space.recognise(str(silent_2s))
    assert probs == {} and "No speech" in text


def test_quota_message(space, wav_2s, monkeypatch):
    monkeypatch.setattr(space, "infer", failing(gr.Error("You have exceeded your GPU quota (10s requested)")))
    assert "daily GPU limit" in space.recognise(str(wav_2s))[1]


def test_other_failures_are_not_called_quota(space, wav_2s, monkeypatch):
    monkeypatch.setattr(space, "infer", failing(RuntimeError("secret detail")))
    text = space.recognise(str(wav_2s))[1]
    assert "try again" in text and "secret" not in text and "daily GPU limit" not in text


def test_page_has_the_disclaimer(space):
    assert "not a diagnostic tool" in str(space.build_demo().get_config_file())


def test_uploads_are_deleted_and_limited(space):
    demo = space.build_demo()
    assert demo.delete_cache == (600, 600)         # check every 10 minutes, delete files older than 10 minutes
    assert space.LAUNCH["max_file_size"] == 10 * 1024 * 1024


@pytest.mark.parametrize("message", ["You have exceeded your ZeroGPU runs limit", "Space app has reached its GPU limit"])
def test_every_gpu_limit_is_explained(space, wav_2s, monkeypatch, message):
    from spaces.zero.errors import ZeroGPUQuotaExceeded
    monkeypatch.setattr(space, "infer", failing(ZeroGPUQuotaExceeded(message)))
    assert "GPU limit" in space.recognise(str(wav_2s))[1]


def test_busy_gpu_is_explained(space, wav_2s, monkeypatch):
    from spaces.zero.errors import ZeroGPUQueueTimeout
    monkeypatch.setattr(space, "infer", failing(ZeroGPUQueueTimeout("No GPU was available after 60s")))
    assert "busy" in space.recognise(str(wav_2s))[1]
