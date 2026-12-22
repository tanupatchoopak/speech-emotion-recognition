# Speech Emotion Deployment Implementation Plan

Status: current, checked 2026-12-22. Code for tasks 1–6 is written; task 4 steps 5–8 and task 5 step 4 wait for the owner.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve the finished speech emotion model through a tested FastAPI/Docker service and a free public Gradio Space.

**Architecture:** One `Recognizer` wraps the existing `01_speech_emotion/src` code. The API (CPU, Docker) and the Space
(ZeroGPU) both call it. Tests and CI use a tiny random model, so they need no dataset and no real weights.

**Tech Stack:** Python 3.12, PyTorch, transformers, FastAPI, prometheus-client, ONNX Runtime, Gradio, Docker, GitHub Actions.

**Spec:** [2026-12-22-speech-emotion-deploy-design.md](../specs/2026-12-22-speech-emotion-deploy-design.md)

## Global Constraints
- Do not edit `01_speech_emotion/src/` or any notebook.
- No audio, datasets or trained models in git. Test audio is synthetic and made at run time.
- Pins: `torch==2.11.0`, `torchaudio==2.11.0`, `transformers==5.27.1`, `fastapi==0.168.4`, `gradio==6.34.0`,
  `onnxruntime==1.32.0`, `prometheus-client==0.27.0`, `spaces==0.53.0`; Python 3.12. (torch and torchaudio 2.11.0 both
  have CPU wheels, and 2.11.0 is on the ZeroGPU list.) Pin the remaining packages to what resolves in Task 1.
- Limits: 10 MB upload, 30 s of audio, at least 0.5 s of speech, low confidence below 0.4.
- Logs and metrics never contain audio, file names or IP addresses.
- The disclaimer text comes from `DISCLAIMER` in `01_speech_emotion/src/app.py`, copied unchanged.
- Files are in English. Work on branch `deploy-service`; the local venv lives outside the repo.
- Publishing the model repo and the Space each need the owner's yes in chat first.

## Review Focus
1. **Digital silence:** `trim_silence` keeps an all-equal clip whole, so silence would pass the 0.5 s check. Expect 422. (Task 1)
2. **Small file, hours of audio:** compressed audio under 10 MB must be rejected without decoding all of it. (Task 1)
3. **Browser recordings (webm/opus, stereo, 48 kHz):** no duration in the header; must still work. (Task 1)
4. **NaN or infinite samples in a float WAV:** expect 422, not NaN in the JSON. (Task 1)
5. **`/health` during a prediction:** must answer straight away, not wait for the model. (Task 2)

## File Structure
```text
03_deploy/
  service/__init__.py     puts 01_speech_emotion/src (or SRC_DIR) on sys.path
  service/audio.py        limits, decoding, AudioError
  service/recognizer.py   model loading and prediction
  service/backends.py     PyTorch and ONNX probability backends
  service/api.py          routes, lock, error mapping
  service/telemetry.py    metrics and JSON log line
  space/app.py, space/requirements.txt, space/README.md
  scripts/export_onnx.py, scripts/benchmark.py, scripts/publish.py, scripts/check_parity.py
  tests/conftest.py, tests/tiny_model.py, tests/test_*.py
  Dockerfile, requirements.txt, requirements-dev.txt, pytest.ini, README.md
.dockerignore
.github/workflows/deploy-ci.yml, .github/workflows/deploy-space.yml
```

---

### Task 1: Recognizer

**Files:** Create `service/__init__.py`, `service/audio.py`, `service/recognizer.py`, `service/backends.py`, both
requirements files, `pytest.ini`, `tests/tiny_model.py`, `tests/conftest.py`, `tests/test_audio.py`, `tests/test_recognizer.py`.

**Interfaces:**
- Consumes from `src/`: `data.{EMOTIONS, SR, load_audio, trim_silence, as_cached}`, `predictors.{load_final, apply_temperature}`,
  `pretrained.load_encoder`.
- Produces:
```python
# audio.py
MAX_BYTES = 10 * 1024 * 1024; MAX_SECONDS = 30.0; MIN_SECONDS = 0.5
class AudioError(ValueError): ...                # message is safe to show to users
def load_speech(path: Path) -> torch.Tensor      # (1, n) at 16 kHz, trimmed, int16-rounded
# backends.py
class Backend(Protocol):
    def predict_proba(self, wave: torch.Tensor) -> np.ndarray   # (8,), before temperature
class TorchBackend(Backend)                      # wraps HeadPredictor
# recognizer.py
@dataclass(frozen=True)
class Prediction: emotion: str; confidence: float; low_confidence: bool; probabilities: dict[str, float]; speech_seconds: float
class Recognizer:
    model_version: str
    def __init__(self, model_dir: Path, *, device="cpu", encoder: str | Path | None = None, model_version="local", backend: Backend | None = None)
    def predict_wave(self, wave: torch.Tensor) -> Prediction
    def predict_file(self, path: Path) -> Prediction
def recognizer_from_env(device="cpu") -> Recognizer
# tests/tiny_model.py, also runnable: python tests/tiny_model.py OUT_DIR
def write_tiny_model(out: Path) -> Path
```

- [ ] **Step 1: Set up.** Create the branch, the external venv (CPU torch wheels), requirements and `pytest.ini`
  (`pythonpath = . tests`). `write_tiny_model` writes `config.json`, `results/final_model.json`
  (`{"model": "wav2vec2 head improved", "temperature": 0.8}`), `results/wav2vec2-base_improved_head.pt` with the keys
  `state_dict, model_name, head_kwargs, feat_mean, feat_std`, and `encoder/`: a seeded random `Wav2Vec2Model`
  (hidden size 32, 2 layers, 2 heads) with its feature extractor. `model_name` is the path of `encoder/`.
- [ ] **Step 2: Write failing audio tests.** Fixture `tone(seconds, sr=16000, channels=1)` returns a synthetic waveform.
```python
def test_matches_existing_pipeline(wav_48k_stereo):
    assert torch.equal(load_speech(wav_48k_stereo), as_cached(trim_silence(load_audio(wav_48k_stereo, SR))))
def test_webm_opus_stereo_48k_loads(webm_2s):            assert 1.5 < load_speech(webm_2s).shape[-1] / SR < 2.5
@pytest.mark.parametrize("fixture, text", [("silent_2s", "No speech"), ("wav_with_nan", "invalid samples"),
    ("text_file_named_wav", "could not be read"), ("empty_file", "could not be read"),
    ("tone_300ms", "at least 0.5"), ("wav_31s", "30 seconds"), ("opus_1h", "30 seconds")])
def test_rejects(fixture, text, request):
    with pytest.raises(AudioError, match=text): load_speech(request.getfixturevalue(fixture))
def test_long_file_is_not_fully_decoded(opus_1h):        # peak decoded length, via a spy on the decoder
    assert decoded_seconds(opus_1h) <= 31
```
- [ ] **Step 3: Run them.** `pytest tests/test_audio.py -q`. Expected: import errors.
- [ ] **Step 4: Implement `load_speech`.** If `soundfile.info` reads the file, check its duration first, then call
  `load_audio`. Otherwise decode with ffmpeg using the same arguments as `_decode_with_ffmpeg` plus `-t 31`. Reject
  non-finite samples and a peak below 1e-4 before trimming. Turn every decoder failure into `AudioError`.
- [ ] **Step 5: Write failing recognizer tests.**
```python
def test_same_probabilities_as_demo(recognizer, tiny_dir, wav_2s):
    old, _, _ = EmotionRecognizer(tiny_dir, torch.device("cpu")).predict(wav_2s, normalize_loudness=False)
    new = recognizer.predict_file(wav_2s).probabilities
    assert list(new) == EMOTIONS and all(abs(new[e] - old[e]) < 1e-5 for e in EMOTIONS)
def test_prediction_is_consistent(recognizer, wav_2s):
    p = recognizer.predict_file(wav_2s)
    assert p.confidence == max(p.probabilities.values()) == p.probabilities[p.emotion]
    assert sum(p.probabilities.values()) == pytest.approx(1) and p.low_confidence == (p.confidence < 0.4)
def test_encoder_loaded_at_startup(recognizer):  assert recognizer.backend.predictor._encoder is not None
def test_from_env_uses_model_dir(monkeypatch, tiny_dir):
    monkeypatch.setenv("MODEL_DIR", str(tiny_dir)); assert recognizer_from_env().model_version == "local"
def test_from_env_requires_revision(monkeypatch):        # MODEL_REPO without MODEL_REVISION
    monkeypatch.delenv("MODEL_DIR", raising=False); monkeypatch.setenv("MODEL_REPO", "x/y")
    with pytest.raises(RuntimeError, match="MODEL_REVISION"): recognizer_from_env()
```
- [ ] **Step 6: Implement.** `recognizer_from_env` uses `MODEL_DIR` first, else `snapshot_download` of `MODEL_REPO` at
  `MODEL_REVISION` (which becomes `model_version`). For the real encoder it downloads `facebook/wav2vec2-base` at a commit
  hash stored in the constant `ENCODER_REVISION` and sets the predictor's `model_name` to that local folder. Look the hash
  up on the Hub while implementing.
- [ ] **Step 7: Run and commit.** `pytest -q` passes. Commit `Add deployable recognizer with audio checks`.

### Task 2: API, metrics and logs

**Files:** Create `service/api.py`, `service/telemetry.py`, `tests/test_api.py`.

**Interfaces:**
- Consumes: Task 1's `Recognizer`, `recognizer_from_env`, `AudioError`, `MAX_BYTES`.
- Produces: `create_app(load: Callable[[], Recognizer] = recognizer_from_env) -> FastAPI`, run with
  `uvicorn --factory service.api:create_app --no-access-log`. The multipart field is `file`.
  Metrics: `ser_requests_total{status}`, `ser_request_seconds`, `ser_predictions_total{emotion}`, `ser_confidence`,
  `ser_low_confidence_total`, on a registry created per app.

- [ ] **Step 1: Write failing tests.**
```python
def test_predict(client, wav_2s):
    r = post(client, wav_2s); assert r.status_code == 200
    assert set(r.json()) == {"emotion", "confidence", "low_confidence", "probabilities", "speech_seconds", "model_version"}
def test_too_large_is_413(client):            assert post_bytes(client, b"0" * (MAX_BYTES + 1)).status_code == 413
def test_bad_audio_is_422(client, silent_2s): assert "No speech" in post(client, silent_2s).json()["detail"]
def test_missing_file_is_422(client):         assert client.post("/predict").status_code == 422
def test_temp_file_deleted(client, wav_2s, silent_2s, upload_dir):
    post(client, wav_2s); post(client, silent_2s); assert list(upload_dir.iterdir()) == []
def test_temp_file_deleted_when_model_crashes(crashing_client, wav_2s, upload_dir):
    assert post(crashing_client, wav_2s).status_code == 500; assert list(upload_dir.iterdir()) == []
def test_health_503_until_loaded(slow_loading_client):   # load() blocks on an Event
    assert slow_loading_client.get("/health").status_code == 503
def test_health_200(client):                  assert client.get("/health").json() == {"status": "ok", "model_version": "local"}
def test_health_answers_during_prediction(blocked_client):   # predict_file blocks on an Event
    assert blocked_client.get("/health", timeout=2).status_code == 200
def test_one_prediction_at_a_time(counting_client):          # 4 parallel posts
    assert counting_client.max_concurrent == 1
def test_metrics(client, wav_2s):
    post(client, wav_2s); text = client.get("/metrics").text
    assert 'ser_requests_total{status="200"} 1.0' in text and "ser_confidence_count 1.0" in text
def test_log_is_private(client, wav_2s, caplog):
    post(client, wav_2s, name="somebody-private.wav"); line = json.loads(caplog.messages[-1])
    assert set(line) == {"request_id", "status", "latency_ms", "speech_seconds", "emotion", "confidence"}
    assert "somebody" not in caplog.text
```
- [ ] **Step 2: Run them.** `pytest tests/test_api.py -q`. Expected: import errors.
- [ ] **Step 3: Implement.** Load the model in a background thread started by the lifespan handler; `/predict` returns 503
  until it is ready. Reject on `Content-Length` before reading the body, allowing 64 KB of multipart overhead, then count
  the real file bytes. Run predictions in a worker thread behind a lock. Metrics and logs cover `/predict` only. The
  OpenAPI description is the disclaimer.
- [ ] **Step 4: Run and commit.** `pytest -q` passes. Commit `Add prediction API with metrics`.

### Task 3: Docker and CI

**Files:** Create `03_deploy/Dockerfile`, `.dockerignore`, `.github/workflows/deploy-ci.yml`, `tests/smoke.py`.

**Interfaces:** Produces an image listening on port 8000, configured by the Task 1 environment variables.
`python tests/smoke.py URL` exits 0 on success.

- [ ] **Step 1: Write `smoke.py`** (standard library only). Wait up to 60 s for `/health`, post a generated WAV, check
  status 200 and probabilities summing to 1, then check that `/metrics` contains `ser_requests_total`.
- [ ] **Step 2: Write the Dockerfile.** `python:3.12-slim`, ffmpeg, CPU torch wheels, non-root user, a `HEALTHCHECK` on
  `/health`, build context at the repo root, only `03_deploy/service` and `01_speech_emotion/src` copied. No weights in
  the image. `.dockerignore` excludes everything except those paths and the requirements file.
- [ ] **Step 3: Write the workflow.** Run on push and pull request for `03_deploy/**`, `01_speech_emotion/src/**`,
  `.dockerignore` and the workflow itself, with `contents: read` permission. Two parallel jobs: `test` (install ffmpeg,
  `pytest -q`) and `docker` (build, make the tiny model, start the container with it mounted read-only, run `smoke.py`,
  print container logs on failure). The tiny model's `model_name` must be its path inside the container, so
  `tiny_model.py` takes `--encoder-path`.
- [ ] **Step 4: Verify.** Run `smoke.py` against a local uvicorn. Commit `Add Docker image and CI`, push the branch, and
  confirm that both jobs are green.

### Task 4: Demo Space

**Files:** Create `space/app.py`, `space/requirements.txt`, `space/README.md`, `scripts/publish.py`,
`scripts/check_parity.py`, `.github/workflows/deploy-space.yml`, `tests/test_space.py`, `tests/test_publish.py`.

**Interfaces:**
- Consumes: `Recognizer.predict_wave`, `load_speech`, `recognizer_from_env`.
- Produces: `space/app.py: recognise(path: str | None) -> tuple[dict[str, float], str]` and `build_demo() -> gr.Blocks`;
  `publish.py model --model-dir DIR --repo ID` and `publish.py space --repo ID --model-repo ID --model-revision SHA`,
  both with `--dry-run`.

- [ ] **Step 1: Write failing tests.**
```python
def test_no_clip(space):               assert space.recognise(None) == ({}, "Record or upload a clip first.")
def test_result(space, wav_2s):        probs, text = space.recognise(wav_2s); assert len(probs) == 8 and "Prediction" in text
def test_audio_error_is_text(space, silent_2s):  assert "No speech" in space.recognise(silent_2s)[1]
def test_quota_message(space, wav_2s, quota_error):          # the GPU call raises gr.Error("... quota ...")
    assert "daily GPU limit" in space.recognise(wav_2s)[1]
def test_space_bundle(tmp_path):       # files needed to start, and nothing private
    names = build_space_bundle(tmp_path); assert {"app.py", "README.md", "service/recognizer.py", "src/predictors.py"} <= names
    assert not any(n.endswith((".pt", ".wav", ".csv", ".ipynb")) for n in names)
def test_model_bundle(tiny_dir, tmp_path):
    assert build_model_bundle(tiny_dir, tmp_path) == {"config.json", "results/final_model.json",
        "results/wav2vec2-base_improved_head.pt", "README.md"}
```
- [ ] **Step 2: Implement the demo.** Import `spaces` before torch. Load the model at module level, on `cuda` when
  available. Decode audio on the CPU; only the function around `predict_wave` has `@spaces.GPU(duration=10)`. The page
  has the disclaimer, microphone/upload input, probabilities, and links to the repo and model card. No example clips.
- [ ] **Step 3: Write the Space README.** YAML: `sdk: gradio`, `sdk_version: 6.34.0`, `python_version: 3.12.12`,
  `app_file: app.py`. The model repo README is `MODEL_CARD.md` plus YAML `license: cc-by-nc-sa-4.0` and the RAVDESS citation.
- [ ] **Step 4: Run and commit.** `pytest -q` passes and the page works locally with the tiny model in a browser. Commit
  `Add Gradio Space and publishing scripts`.
- [ ] **Step 5: Check the real model.** Needs the owner's four Drive files. `check_parity.py --model-dir DIR --ravdess DIR`
  picks the same 30 clips as step 10 (`sample(30, random_state=0)` on the final model's test rows) and matches them by
  file name. Expected: `30/30 agree`. Stop and investigate anything less.
- [ ] **Step 6: Publish the model.** Show the dry-run file list, ask the owner, then publish and record the commit hash.
- [ ] **Step 7: Publish the Space.** Ask the owner first. `deploy-space.yml` is `workflow_dispatch` only and uses the
  `HF_TOKEN` secret, which the owner adds. The workflow must be on `main` before GitHub can run it, so this follows the merge.
- [ ] **Step 8: Verify.** Open the Space signed out, upload a synthetic clip, and get a prediction.

### Task 5: Speed comparison

**Files:** Create `scripts/export_onnx.py`, `scripts/benchmark.py`, `tests/test_onnx.py`. Modify `service/backends.py`,
`service/recognizer.py`, and `scripts/publish.py` if ONNX is chosen.

**Interfaces:** Produces `OnnxBackend(encoder_path: Path, predictor: HeadPredictor)`,
`export_encoder(encoder, out: Path) -> Path` (input `(1, samples)`, output `(layers + 1, dim)` layer means, dynamic length),
`quantize(src: Path, out: Path) -> Path`, and the environment variable `BACKEND` = `torch` (default), `onnx` or `onnx-int8`.

- [ ] **Step 1: Write failing tests.**
```python
@pytest.mark.parametrize("seconds", [0.5, 2.0, 7.3])
def test_onnx_matches_torch(seconds, torch_backend, onnx_backend):
    w = as_cached(tone(seconds)); assert np.allclose(torch_backend.predict_proba(w), onnx_backend.predict_proba(w), atol=1e-3)
def test_int8_returns_probabilities(int8_backend):  assert int8_backend.predict_proba(tone(2.0)).sum() == pytest.approx(1, abs=1e-4)
def test_unknown_backend(monkeypatch):
    monkeypatch.setenv("BACKEND", "fast")
    with pytest.raises(ValueError, match="torch, onnx, onnx-int8"): recognizer_from_env()
```
- [ ] **Step 2: Implement and run.** `pytest -q` passes. Commit `Add ONNX backends`.
- [ ] **Step 3: Write `benchmark.py`.** For each backend, in its own process and one after another: 5 warm-up clips, then
  one pass over the 120 validation clips (actors 21–22), recording latency and predictions together. Report median and p95
  latency, peak memory, file size, macro-F1 and agreement with PyTorch. Same thread count for all; print CPU and thread count.
- [ ] **Step 4: Run it on the real model and decide.** Use the fastest backend whose validation macro-F1 is at most 0.01
  below PyTorch; otherwise keep PyTorch. Run `--split test` once, for the chosen backend only. If ONNX wins, publishing
  the ONNX file is a new publication and needs the owner's yes.
- [ ] **Step 5: Commit** `Add CPU benchmark and choose backend`, with the result table in `03_deploy/README.md`.

### Task 6: Documentation

**Files:** Create `03_deploy/README.md`. Modify `README.md`, `01_speech_emotion/MODEL_CARD.md` (links only), `SPEC.md`,
`DECISIONS.md` (add D-009), `PLAN.md`.

- [ ] **Step 1: Write `03_deploy/README.md`:** demo link, diagram, run commands for uvicorn and Docker, a `curl` example,
  metrics, privacy, benchmark, and a limitations section saying the API is not hosted and has no real traffic.
- [ ] **Step 2: Update the continuity docs** with `/sync-docs`. `SPEC.md` gains the deployment scope and D-009 records the
  free Space choice.
- [ ] **Step 3: Verify.** Run every README command that works on this machine; Docker commands are covered by CI. Commit
  `Document deployment`.

## Order and dependencies
Tasks 1 to 3 need nothing from the owner. Task 4 steps 5 to 8 and Task 5 steps 4 to 5 need the Drive files. If those are
late, do Task 4 steps 1 to 4, then Task 5 steps 1 to 3, then Task 6.
