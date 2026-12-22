import subprocess

import pytest
import torch
from conftest import tone, write_wav
from data import SR, as_cached, load_audio, trim_silence

from service import audio
from service.audio import AudioError, load_speech


def test_matches_existing_pipeline(wav_48k_stereo):
    assert torch.equal(load_speech(wav_48k_stereo), as_cached(trim_silence(load_audio(wav_48k_stereo, SR))))


def test_webm_opus_stereo_48k_loads(webm_2s):
    assert 1.5 < load_speech(webm_2s).shape[-1] / SR < 2.5


@pytest.mark.parametrize("fixture, text", [
    ("silent_2s", "No speech"), ("wav_with_nan", "invalid samples"), ("text_file_named_wav", "could not be read"),
    ("empty_file", "could not be read"), ("tone_300ms", "at least 0.5"), ("wav_31s", "30 seconds"),
    ("webm_2min", "30 seconds")])
def test_rejects(fixture, text, request):
    with pytest.raises(AudioError, match=text):
        load_speech(request.getfixturevalue(fixture))


def test_long_file_is_not_fully_decoded(webm_2min, monkeypatch):
    decoded, original = [], audio.decode_with_ffmpeg
    monkeypatch.setattr(audio, "decode_with_ffmpeg", lambda p: decoded.append(original(p)) or decoded[-1])
    with pytest.raises(AudioError):
        load_speech(webm_2min)
    assert decoded[0].shape[-1] / SR <= 31


def test_odd_sample_rate_avoids_the_huge_resampling_filter(odd_rate_wav, monkeypatch):
    # torchaudio needs about 2.8 GB of filters for 44,101 -> 16,000 Hz
    monkeypatch.setattr(audio.AF, "resample", lambda *a: pytest.fail("resampled with torchaudio"))
    assert 1.5 < load_speech(odd_rate_wav).shape[-1] / SR < 2.5


def test_playlist_cannot_pull_in_other_files(wav_2s, tmp_path):
    playlist = tmp_path / "list.wav"
    playlist.write_text(f"ffconcat version 1.0\nfile '{wav_2s.name}'\n")
    with pytest.raises(AudioError, match="could not be read"):
        load_speech(playlist)


def test_file_with_a_false_length_is_not_fully_decoded(tmp_path, monkeypatch):
    """2 minutes of FLAC whose header claims 2 seconds, with a damaged first frame, so libsndfile gives up."""
    path = tmp_path / "false.flac"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=120", "-ar", "16000", str(path)],
                   check=True)
    data = bytearray(path.read_bytes())
    data[22:26] = (32_000).to_bytes(4, "big")          # low 32 bits of the sample count in STREAMINFO
    first_frame = data.index(b"\xff\xf8", 42)
    data[first_frame + 6:first_frame + 40] = bytes(34)
    path.write_bytes(data)
    decoded, original = [], subprocess.run

    def run(*args, **kwargs):
        out = original(*args, **kwargs)
        decoded.append(len(out.stdout) / 4 / SR)
        return out
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(AudioError):
        load_speech(path)
    assert decoded and max(decoded) <= 31


def test_absurdly_loud_samples_are_rejected(tmp_path):
    with pytest.raises(AudioError, match="invalid samples"):
        load_speech(write_wav(tmp_path / "loud.wav", tone(2.0) * 1e21, subtype="FLOAT"))
