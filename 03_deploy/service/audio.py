"""Turn an untrusted audio file into the waveform the model was trained on, or explain why it cannot be used."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from data import SR, as_cached, trim_silence

MAX_BYTES = 10 * 1024 * 1024
MAX_SECONDS = 30.0
MIN_SECONDS = 0.5
SILENCE_PEAK = 1e-4
ABSURD_PEAK = 1e4        # full scale is 1; far larger samples come from a damaged file and overflow later

# torchaudio builds a filter that grows with sample_rate / gcd(sample_rate, 16000), so an odd rate in a small
# file could use many GB of memory. Other rates are resampled by ffmpeg.
COMMON_RATES = {8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 88_200, 96_000, 176_400, 192_000}
# Audio containers only: ffmpeg would otherwise also open playlists, which can point at other files.
FFMPEG_FORMATS = "matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,aac,ogg,mp3,wav,flac,caf,aiff,amr"

UNREADABLE = "The audio file could not be read."
TOO_LONG = f"The audio is longer than {MAX_SECONDS:.0f} seconds."


class AudioError(ValueError):
    """The clip cannot be used. The message is safe to show to users."""


def decode_with_ffmpeg(path: Path) -> torch.Tensor:
    """Like data._decode_with_ffmpeg, but stops just after the length limit."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-format_whitelist", FFMPEG_FORMATS, "-i", str(path), "-vn",
             "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
            capture_output=True, check=True, timeout=30)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise AudioError(UNREADABLE) from e
    return torch.from_numpy(np.frombuffer(out.stdout, dtype=np.float32).copy()).unsqueeze(0)


def _decode(path: Path) -> torch.Tensor:
    """The same steps as data.load_audio, whose ffmpeg fallback has no limits and is not safe for uploads."""
    try:
        info = sf.info(str(path))
    except (RuntimeError, TypeError):      # not a format libsndfile knows
        return decode_with_ffmpeg(path)
    if info.duration > MAX_SECONDS:
        raise AudioError(TOO_LONG)
    if info.samplerate not in COMMON_RATES:
        return decode_with_ffmpeg(path)
    try:
        samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
    except RuntimeError:                   # the header was fine but the content is not
        return decode_with_ffmpeg(path)
    wave = torch.from_numpy(samples.T).mean(0, keepdim=True)
    return wave if rate == SR else AF.resample(wave, rate, SR)


def load_speech(path: Path) -> torch.Tensor:
    """(1, samples) at 16 kHz, silence-trimmed and rounded to int16, exactly as in training and evaluation."""
    wave = _decode(Path(path))
    if wave.shape[-1] == 0:
        raise AudioError(UNREADABLE)
    if wave.shape[-1] > MAX_SECONDS * SR:
        raise AudioError(TOO_LONG)
    if not torch.isfinite(wave).all() or wave.abs().max() > ABSURD_PEAK:
        raise AudioError("The audio contains invalid samples.")
    if wave.abs().max() < SILENCE_PEAK:    # trim_silence keeps a completely silent clip whole
        raise AudioError("No speech was found in the audio.")
    wave = as_cached(trim_silence(wave))
    if wave.shape[-1] < MIN_SECONDS * SR:
        raise AudioError(f"Please record at least {MIN_SECONDS} seconds of speech.")
    return wave
