# Serving the speech emotion model

Takes the final model of [01_speech_emotion](../01_speech_emotion/README.md) out of the notebooks: a tested prediction
API in Docker, and a Gradio demo for Hugging Face Spaces. Both use the same pipeline as the evaluation.

**Learning project, not a diagnostic tool.** Do not use it to judge real people. Scores and limits are in the
[model card](../01_speech_emotion/MODEL_CARD.md).

```text
audio -> checks -> Recognizer -> FastAPI: /predict /health /metrics   (Docker, CPU)
                              -> Gradio page                          (Hugging Face Space, GPU)
```

## Status
- API, Docker image, tests and CI work, using a tiny random model.
- The demo is **not published yet**, and the speed comparison has **not been run on the real model yet**.
- The API is not hosted anywhere and has no real traffic, so there is no live monitoring to show.

## Run the API
Python 3.12 and ffmpeg are needed. Commands start in `03_deploy/`.

```bash
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python tests/tiny_model.py tiny        # a random model: the service runs, but its answers mean nothing
MODEL_DIR=tiny uvicorn --factory service.api:create_app --no-access-log
curl -F "file=@clip.wav" http://localhost:8000/predict
```

With Docker, from the repository root, where `MODEL` is the absolute path of a real model folder:

```bash
docker build -f 03_deploy/Dockerfile -t speech-emotion .
docker run -p 8000:8000 -v "$MODEL:/model:ro" -e MODEL_DIR=/model speech-emotion
```

| Variable | Meaning |
|---|---|
| `MODEL_DIR` | Folder with `config.json`, `results/final_model.json` and `results/wav2vec2-base_improved_head.pt` |
| `MODEL_REPO`, `MODEL_REVISION` | Instead of `MODEL_DIR`: a Hugging Face model repo and its commit hash |
| `BACKEND` | `torch` (default), `onnx` or `onnx-int8`; the ONNX files come from `scripts/export_onnx.py` |
| `UPLOAD_DIR` | Where the temporary copy of an upload goes (default: the system temp folder) |

## Behaviour
- `POST /predict` takes one file of at most 10 MB and 30 seconds, with at least 0.5 seconds of speech.
- Errors: 411 no `Content-Length`, 413 too large, 422 unusable audio with the reason, 503 model still loading.
- One prediction runs at a time. `/health` keeps answering meanwhile.
- `/metrics` (Prometheus) has request counts by status, latency, predicted emotions and confidence.
- **Privacy:** the API deletes the temporary copy after each prediction. Logs hold status, latency, speech length,
  emotion and confidence, never audio, file names or addresses. The demo deletes uploads within about 20 minutes.

## Tests
```bash
pytest -q
```

They use synthetic audio and the tiny random model, so nothing is downloaded. One test checks that the service gives the
same probabilities as the notebook demo. CI also builds the image, starts it and calls it.

## Scripts
| Script | Use |
|---|---|
| `scripts/check_parity.py` | Compares the service with the step 8 predictions on the 30 clips of the step 10 check |
| `scripts/export_onnx.py` | Exports the encoder to ONNX and int8 |
| `scripts/benchmark.py` | Speed, memory and macro-F1 per backend; picks the fastest within 0.01 macro-F1 of PyTorch |
| `scripts/publish.py` | Publishes the model or the Space (`--dry-run` lists the files) |

The Space is deployed by the manually started `deploy-space` workflow, which needs an `HF_TOKEN` secret.
