import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from service import api
from service.audio import MAX_BYTES


class Wrapper:
    """The real recognizer with a hook that runs before each prediction."""

    def __init__(self, recognizer, before):
        self.recognizer, self.before, self.model_version = recognizer, before, recognizer.model_version

    def predict_file(self, path):
        self.before()
        return self.recognizer.predict_file(path)


def wait_ready(client):
    deadline = time.monotonic() + 10
    while client.get("/health").status_code != 200:
        assert time.monotonic() < deadline, "the model did not load"
        time.sleep(0.01)
    return client


def post(client, path, name="clip.wav"):
    return client.post("/predict", files={"file": (name, path.read_bytes())})


@pytest.fixture(autouse=True)
def upload_dir(tmp_path, monkeypatch):
    folder = tmp_path / "uploads"
    folder.mkdir()
    monkeypatch.setenv("UPLOAD_DIR", str(folder))
    return folder


@pytest.fixture
def make_client(recognizer):
    opened = []

    def make(before=lambda: None, load=None):
        client = TestClient(api.create_app(load or (lambda: Wrapper(recognizer, before))), raise_server_exceptions=False)
        opened.append(client)
        return client.__enter__()

    yield make
    for client in opened:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return wait_ready(make_client())


def test_predict(client, wav_2s):
    r = post(client, wav_2s)
    assert r.status_code == 200
    assert set(r.json()) == {"emotion", "confidence", "low_confidence", "probabilities", "speech_seconds", "model_version"}


def test_too_large_is_413(client):
    assert client.post("/predict", files={"file": ("a.wav", b"0" * (MAX_BYTES + 1))}).status_code == 413


def test_huge_body_is_refused_before_reading(client):
    r = client.post("/predict", content=b"", headers={"Content-Length": str(MAX_BYTES * 10)})
    assert r.status_code == 413


def test_body_without_length_is_refused(client):
    assert client.post("/predict", content=iter([b"x"])).status_code == 411


def test_bad_audio_is_422(client, silent_2s):
    r = post(client, silent_2s)
    assert r.status_code == 422 and "No speech" in r.json()["detail"]


def test_missing_file_is_422(client):
    assert client.post("/predict", data={"x": "y"}).status_code == 422


def test_temp_file_deleted(client, wav_2s, silent_2s, upload_dir):
    post(client, wav_2s)
    post(client, silent_2s)
    assert list(upload_dir.iterdir()) == []


def test_temp_file_exists_only_during_prediction(make_client, wav_2s, upload_dir):
    seen = []
    client = wait_ready(make_client(before=lambda: seen.append(len(list(upload_dir.iterdir())))))
    post(client, wav_2s)
    assert seen == [1] and list(upload_dir.iterdir()) == []


def test_temp_file_deleted_when_model_crashes(make_client, wav_2s, upload_dir):
    def crash():
        raise RuntimeError("secret internal detail")
    client = wait_ready(make_client(before=crash))
    r = post(client, wav_2s)
    assert r.status_code == 500 and "secret" not in r.text
    assert list(upload_dir.iterdir()) == []
    assert 'ser_requests_total{status="500"} 1.0' in client.get("/metrics").text


def test_not_ready_until_loaded(make_client, recognizer, wav_2s):
    release = threading.Event()
    client = make_client(load=lambda: release.wait(10) and recognizer)
    try:
        assert client.get("/health").status_code == 503
        assert post(client, wav_2s).status_code == 503
    finally:
        release.set()
    wait_ready(client)


def test_failed_load_is_reported(make_client):
    def load():
        raise RuntimeError("no model")
    client = make_client(load=load)
    time.sleep(0.1)
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "failed"


def test_health_200(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "local"}


def test_health_answers_during_prediction(make_client, wav_2s):
    started, release = threading.Event(), threading.Event()
    client = wait_ready(make_client(before=lambda: (started.set(), release.wait(10))))
    with ThreadPoolExecutor(2) as pool:
        prediction = pool.submit(post, client, wav_2s)
        try:
            assert started.wait(5)
            assert pool.submit(client.get, "/health").result(timeout=2).status_code == 200
        finally:
            release.set()
        assert prediction.result(10).status_code == 200


def test_one_prediction_at_a_time(make_client, wav_2s):
    running, most, guard = [], [], threading.Lock()

    def before():
        with guard:
            running.append(1)
            most.append(len(running))
        time.sleep(0.05)
        with guard:
            running.pop()

    client = wait_ready(make_client(before=before))
    with ThreadPoolExecutor(4) as pool:
        assert [r.status_code for r in pool.map(lambda _: post(client, wav_2s), range(4))] == [200] * 4
    assert max(most) == 1


def test_metrics(client, wav_2s, silent_2s):
    emotion = post(client, wav_2s).json()["emotion"]
    post(client, silent_2s)
    text = client.get("/metrics").text
    assert 'ser_requests_total{status="200"} 1.0' in text
    assert 'ser_requests_total{status="422"} 1.0' in text
    assert "ser_request_seconds_count 2.0" in text
    assert "ser_confidence_count 1.0" in text
    assert f'ser_predictions_total{{emotion="{emotion}"}} 1.0' in text


def test_log_is_private(client, wav_2s, caplog):
    with caplog.at_level(logging.INFO, logger="ser"):
        post(client, wav_2s, name="somebody-private.wav")
    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "ser"]
    assert len(lines) == 1
    assert set(lines[0]) == {"request_id", "status", "latency_ms", "speech_seconds", "emotion", "confidence"}
    assert "somebody" not in caplog.text and "testclient" not in caplog.text


def test_docs_carry_the_disclaimer(client):
    assert "not a diagnostic tool" in client.get("/openapi.json").json()["info"]["description"]


def test_disclaimer_matches_the_demo():
    from app import DISCLAIMER

    from service.text import DISCLAIMER as SERVICE_DISCLAIMER
    assert SERVICE_DISCLAIMER == DISCLAIMER


def test_chunked_body_with_a_false_length_is_refused(client):
    r = client.post("/predict", content=iter([b"x"]), headers={"Content-Length": "1", "Transfer-Encoding": "chunked"})
    assert r.status_code == 411
