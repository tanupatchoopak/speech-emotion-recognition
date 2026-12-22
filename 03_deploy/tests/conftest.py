from __future__ import annotations

import subprocess

import numpy as np
import pytest
import soundfile as sf
import torch
from tiny_model import write_tiny_model


def tone(seconds: float, sr: int = 16_000, channels: int = 1) -> torch.Tensor:
    """A synthetic, voice-like buzz of shape (channels, samples)."""
    t = torch.arange(int(seconds * sr)) / sr
    wave = sum(torch.sin(2 * torch.pi * 140 * k * t) / k for k in range(1, 6))
    wave = 0.2 * wave * (0.6 + 0.4 * torch.sin(2 * torch.pi * 3 * t))
    return torch.stack([wave * (1 - 0.3 * c) for c in range(channels)]).float()


def write_wav(path, wave, sr=16_000, subtype="PCM_16"):
    sf.write(str(path), wave.numpy().T, sr, subtype=subtype, format="WAV")
    return path


def encode(path, seconds, *args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=200:duration={seconds}",
                    *args, str(path)], check=True)
    return path


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    return write_tiny_model(tmp_path_factory.mktemp("tiny"))


@pytest.fixture(scope="session")
def recognizer(tiny_dir):
    from service.recognizer import Recognizer
    return Recognizer(tiny_dir)


@pytest.fixture
def wav_2s(tmp_path):
    return write_wav(tmp_path / "ok.wav", tone(2.0))


@pytest.fixture
def wav_48k_stereo(tmp_path):
    silence = torch.zeros(2, 24_000)
    return write_wav(tmp_path / "stereo.wav", torch.cat([silence, tone(2.0, 48_000, 2), silence], 1), 48_000)


@pytest.fixture(scope="session")
def webm_2s(tmp_path_factory):
    return encode(tmp_path_factory.mktemp("webm") / "rec.webm", 2, "-ac", "2", "-ar", "48000", "-c:a", "libopus")


@pytest.fixture
def silent_2s(tmp_path):
    return write_wav(tmp_path / "silent.wav", torch.zeros(1, 32_000))


@pytest.fixture
def wav_with_nan(tmp_path):
    wave = tone(2.0)
    wave[0, 100] = float("nan")
    return write_wav(tmp_path / "nan.wav", wave, subtype="FLOAT")


@pytest.fixture
def text_file_named_wav(tmp_path):
    (tmp_path / "text.wav").write_text("this is not audio")
    return tmp_path / "text.wav"


@pytest.fixture
def empty_file(tmp_path):
    (tmp_path / "empty.wav").touch()
    return tmp_path / "empty.wav"


@pytest.fixture
def tone_300ms(tmp_path):
    return write_wav(tmp_path / "short.wav", tone(0.3))


@pytest.fixture
def wav_31s(tmp_path):
    return write_wav(tmp_path / "long.wav", tone(31))


@pytest.fixture(scope="session")
def webm_2min(tmp_path_factory):
    return encode(tmp_path_factory.mktemp("webm") / "long.webm", 120, "-c:a", "libopus", "-b:a", "8k")


@pytest.fixture
def odd_rate_wav(tmp_path):
    return write_wav(tmp_path / "odd.wav", tone(2.0, 44_101), 44_101)
