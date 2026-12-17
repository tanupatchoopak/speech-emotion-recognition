"""Data loading and preprocessing for speech emotion recognition (RAVDESS + own recordings).

Pipeline for one clip:
    file -> load_audio (mono, 16 kHz) -> trim_silence -> [cached]
         -> fix_length (crop/pad to a fixed number of samples)
         -> LogMel (1, n_mels, frames) -> normalise with train-set mean/std
"""
from __future__ import annotations

import hashlib
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as AF
from torch.utils.data import Dataset

SR = 16_000
EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
EMO2ID = {e: i for i, e in enumerate(EMOTIONS)}
RAVDESS_URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
RAVDESS_N_FILES = 1440


# ---------------------------------------------------------------- dataset files and metadata

def ensure_ravdess(cache: Path, data_dir: Path) -> list[Path]:
    """Download the RAVDESS speech zip into `cache` (once) and extract it into `data_dir` (if needed).

    Checks that all 1,440 files are there, so an interrupted download or extraction is redone
    instead of silently training on part of the data.
    """
    cache, data_dir = Path(cache), Path(data_dir)
    files = sorted(data_dir.glob("Actor_*/*.wav"))
    if len(files) == RAVDESS_N_FILES:
        return files
    zip_path = cache / "Audio_Speech_Actors_01-24.zip"
    if zip_path.exists() and not zipfile.is_zipfile(zip_path):
        print("the zip is incomplete or damaged, downloading it again")
        zip_path.unlink()
    if not zip_path.exists():
        print("downloading ~208 MB ...")
        cache.mkdir(parents=True, exist_ok=True)
        partial = zip_path.with_suffix(".part")
        urllib.request.urlretrieve(RAVDESS_URL, partial)
        partial.rename(zip_path)                 # only a complete download gets the final name
    if files:
        print(f"found {len(files)} of {RAVDESS_N_FILES} files, extracting again")
    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    files = sorted(data_dir.glob("Actor_*/*.wav"))
    if len(files) != RAVDESS_N_FILES:
        raise RuntimeError(f"expected {RAVDESS_N_FILES} RAVDESS files after extraction, found {len(files)}")
    return files


def parse_ravdess_name(path: Path) -> dict:
    """03-01-06-01-02-01-12.wav -> labels (see the step 1 notebook for the format)."""
    path = Path(path)
    _, _, emo, inten, stmt, rep, actor = map(int, path.stem.split("-"))
    return {
        "path": str(path), "emotion": EMOTIONS[emo - 1],
        "intensity": "strong" if inten == 2 else "normal",
        "statement": stmt, "repetition": rep, "actor": actor,
        "gender": "male" if actor % 2 else "female",
    }


def split_of(actor: int) -> str:
    """Speaker-independent split decided in step 1."""
    if actor in (23, 24):
        return "test"
    if actor in (21, 22):
        return "val"
    return "train"


def build_metadata(files) -> pd.DataFrame:
    df = pd.DataFrame(parse_ravdess_name(p) for p in files)
    df["split"] = df["actor"].map(split_of)
    df["label"] = df["emotion"].map(EMO2ID)
    return df


def parse_my_recording_name(path: Path) -> dict:
    """p01_angry_1.wav -> speaker p01, emotion angry, take 1."""
    path = Path(path)
    parts = path.stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"{path.name}: expected <speaker>_<emotion>_<take>, e.g. p01_angry_1.wav")
    speaker, emotion, take = parts[:3]
    if emotion not in EMO2ID:
        raise ValueError(f"{path.name}: unknown emotion '{emotion}', expected one of {EMOTIONS}")
    return {"path": str(path), "speaker": speaker, "emotion": emotion,
            "take": take, "label": EMO2ID[emotion], "split": "own"}


def load_my_recordings(folder: Path) -> pd.DataFrame:
    """Metadata for your own recordings (step 2). Files that do not follow the naming rule are skipped."""
    rows = []
    for p in sorted(Path(folder).glob("*")):
        if p.suffix.lower() not in {".wav", ".m4a", ".mp3", ".ogg", ".flac", ".aac"}:
            continue
        try:
            rows.append(parse_my_recording_name(p))
        except ValueError as e:
            print("skipped:", e)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- audio

def _decode_with_ffmpeg(path: Path, sr: int) -> torch.Tensor:
    """Decode formats libsndfile cannot read (m4a, aac, ...) with ffmpeg; returns mono at `sr`."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True, check=True)
    return torch.from_numpy(np.frombuffer(out.stdout, dtype=np.float32).copy()).unsqueeze(0)


def load_audio(path, sr: int = SR) -> torch.Tensor:
    """Load any audio file as a mono float tensor of shape (1, samples) at `sr` Hz."""
    try:
        wav, orig_sr = sf.read(str(path), dtype="float32", always_2d=True)  # (samples, channels)
    except RuntimeError:  # libsndfile cannot read this format (e.g. m4a)
        return _decode_with_ffmpeg(path, sr)
    wav = torch.from_numpy(wav.T).mean(0, keepdim=True)
    if orig_sr != sr:
        wav = AF.resample(wav, orig_sr, sr)
    return wav


def trim_silence(wav: torch.Tensor, sr: int = SR, top_db: float = 35.0,
                 frame: int = 400, hop: int = 160, pad_s: float = 0.1) -> torch.Tensor:
    """Cut leading/trailing parts quieter than (loudest frame - top_db), keeping `pad_s` of margin."""
    if wav.shape[-1] < frame:
        return wav
    frames = wav[0].unfold(0, frame, hop)
    rms_db = 20 * torch.log10(frames.pow(2).mean(1).sqrt() + 1e-8)
    idx = (rms_db > rms_db.max() - top_db).nonzero().flatten()
    pad = int(pad_s * sr)
    start = max(0, idx[0].item() * hop - pad)
    end = min(wav.shape[-1], idx[-1].item() * hop + frame + pad)
    return wav[..., start:end]


def fix_length(wav: torch.Tensor, n: int, mode: str = "center") -> torch.Tensor:
    """Crop or zero-pad to exactly `n` samples.

    mode="center": deterministic, for val/test.
    mode="random": random crop/offset, a light augmentation for training.
    """
    length = wav.shape[-1]
    if length >= n:
        extra = length - n
        start = int(torch.randint(0, extra + 1, (1,))) if mode == "random" else extra // 2
        return wav[..., start:start + n]
    pad = n - length
    left = int(torch.randint(0, pad + 1, (1,))) if mode == "random" else pad // 2
    return F.pad(wav, (left, pad - left))


class LogMel(torch.nn.Module):
    """Waveform (1, samples) -> log-mel spectrogram in dB, shape (1, n_mels, frames)."""

    def __init__(self, sr: int = SR, n_fft: int = 1024, hop_length: int = 256, n_mels: int = 64):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
        self.to_db = torchaudio.transforms.AmplitudeToDB(top_db=80)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.to_db(self.mel(wav))


# ---------------------------------------------------------------- caching and statistics

def to_int16(w: torch.Tensor) -> torch.Tensor:
    return (w.clamp(-1, 1) * 32767).round().to(torch.int16)


def from_int16(w: torch.Tensor) -> torch.Tensor:
    return w.float() / 32767


def as_cached(w: torch.Tensor) -> torch.Tensor:
    """Round a waveform exactly as the cache stores it, so new audio (the demo) gets the same input
    as the clips the models were trained and evaluated on."""
    return from_int16(to_int16(w))


def file_fingerprints(paths) -> list[str]:
    """Size + content hash of every file. A cache keyed only by file names would keep serving the
    old audio after a recording is replaced under the same name."""
    out = []
    for p in paths:
        b = Path(p).read_bytes()
        out.append(f"{len(b)}:{hashlib.blake2b(b, digest_size=16).hexdigest()}")
    return out


def cache_matches(saved: dict, cache_file: Path, paths: list[str], fingerprints: list[str]) -> bool:
    """True if a saved cache was built from exactly these files. A cache from before fingerprints
    existed is trusted once and upgraded in place."""
    if saved.get("paths") != paths:
        return False
    if "fingerprints" not in saved:
        saved["fingerprints"] = fingerprints
        torch.save(saved, cache_file)
        print(f"{Path(cache_file).name}: added file fingerprints to an older cache")
        return True
    return saved["fingerprints"] == fingerprints


def cache_waveforms(paths, cache_file: Path, sr: int = SR) -> list[torch.Tensor]:
    """Load + resample + trim every file once and keep the result as int16 in `cache_file`.

    Resampling 48 kHz audio is the slowest part, so later steps reuse this cache. The cache is rebuilt
    when the file list or the content of any file changes.
    """
    cache_file = Path(cache_file)
    paths = [str(p) for p in paths]
    prints = file_fingerprints(paths)
    if cache_file.exists():
        saved = torch.load(cache_file)
        if saved["sr"] == sr and cache_matches(saved, cache_file, paths, prints):
            return [from_int16(w) for w in saved["waves"]]
        print("cache does not match the files, rebuilding")
    int16 = [to_int16(trim_silence(load_audio(p, sr), sr)) for p in paths]
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"paths": paths, "fingerprints": prints, "sr": sr, "waves": int16}, cache_file)
    return [from_int16(w) for w in int16]


@torch.no_grad()
def compute_norm_stats(waves, logmel: LogMel, n_samples: int) -> tuple[float, float]:
    """Mean and std of the log-mel values over the given (train) waveforms."""
    total, total_sq, count = 0.0, 0.0, 0
    for w in waves:
        m = logmel(fix_length(w, n_samples, "center"))
        total += m.sum().item()
        total_sq += m.pow(2).sum().item()
        count += m.numel()
    mean = total / count
    return mean, (total_sq / count - mean ** 2) ** 0.5


# ---------------------------------------------------------------- Dataset

class EmotionDataset(Dataset):
    """Returns (features, label).

    features="logmel": normalised log-mel, shape (1, n_mels, frames), for the CNN (step 5)
    features="wave":   raw waveform, shape (samples,), for wav2vec2 (step 6)
    """

    def __init__(self, waves, labels, n_samples: int, train: bool = False,
                 features: str = "logmel", logmel: LogMel | None = None,
                 mean: float = 0.0, std: float = 1.0):
        assert len(waves) == len(labels)
        assert features in ("logmel", "wave")
        self.waves, self.labels = waves, list(labels)
        self.n_samples, self.train, self.features = n_samples, train, features
        self.logmel = logmel or LogMel()
        self.mean, self.std = mean, std

    def __len__(self):
        return len(self.waves)

    def __getitem__(self, i):
        w = fix_length(self.waves[i], self.n_samples, "random" if self.train else "center")
        y = self.labels[i]
        if self.features == "wave":
            return w[0], y
        return (self.logmel(w) - self.mean) / self.std, y
