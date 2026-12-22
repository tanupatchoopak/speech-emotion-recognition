import pytest
import torch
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
    monkeypatch.setattr(audio, "load_audio", lambda *a: pytest.fail("resampled with torchaudio"))
    assert 1.5 < load_speech(odd_rate_wav).shape[-1] / SR < 2.5


def test_playlist_cannot_pull_in_other_files(wav_2s, tmp_path):
    playlist = tmp_path / "list.wav"
    playlist.write_text(f"ffconcat version 1.0\nfile '{wav_2s.name}'\n")
    with pytest.raises(AudioError, match="could not be read"):
        load_speech(playlist)
