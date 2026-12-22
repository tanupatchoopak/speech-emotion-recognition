# Speech emotion deployment: design

Status: approved by the owner (2026-12-22). Items marked **(proposed)** are Claude's calls, not the owner's decisions.

## Intent
Turn the finished speech emotion model into a portfolio piece for ML/AI engineering jobs: a demo anyone can open, and a
repo that shows serving, testing, CI, monitoring and performance work. The target role is an assumption **(proposed)**.

## Goals
1. A public Gradio demo on a free Hugging Face Space.
2. A FastAPI service in Docker, built and smoke-tested in GitHub Actions.
3. Automated tests that need no dataset and no real model.
4. Metrics for latency, errors and predictions, without storing audio.
5. A measured before/after CPU speed comparison, reported next to macro-F1.

## Non-goals
- Hosting the API online. The same image can go to Cloud Run later.
- Live production monitoring: the API has no real traffic, and the docs must say so.
- Retraining, a new model, user accounts, or a database.

## Anti-goals
- Suggesting the model can judge real people. The existing disclaimer stays on the demo and in the API docs.
- Audio, datasets or trained models in git (existing invariant in `SPEC.md`).
- Claiming a speedup without the matching accuracy number.

## Constraints
- **Free Spaces:** Docker Spaces need a paid plan. A free account can host up to 2 Gradio Spaces on ZeroGPU, if its email
  is verified and the account is older than 30 days.
- **ZeroGPU:** PyTorch 2.8+, Python 3.12.12 or 3.10.13, Gradio 4+. Models go to `cuda` at module level. Daily GPU quota
  is 2 minutes for anonymous visitors and 5 for free accounts. The disk is not persistent.
- **Notebooks:** every `01_speech_emotion/src/*.py` is embedded in a notebook and must stay identical, so this work does
  not edit `src/`.
- **Local machine:** no Docker, so images are built only in GitHub Actions.
- **Licence:** RAVDESS is CC BY-NC-SA 4.0. The published head uses the same licence, with attribution.
- **Model files** exist only on Google Drive, in `MyDrive/speech_emotion/`.

Sources, read 2026-12-22: [Spaces overview](https://huggingface.co/docs/hub/spaces-overview),
[ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu).

## Approaches
| | Trade-off | Outcome |
|---|---|---|
| A. Free Gradio Space, plus API and Docker in the repo | Free; the API is not online and has no real traffic | **Chosen by the owner** |
| B. Cloud Run | Real hosted API and monitoring; needs a billing card, more setup, slow cold start | Possible later step |
| C. Paid Docker Space | Simple hosted Docker; monthly cost for one demo | Rejected |

## Design (proposed)

```text
audio -> validate -> Recognizer (one shared pipeline) -> FastAPI: /predict /health /metrics   (Docker, CPU)
                                                      -> Gradio page                          (Space, ZeroGPU)
```

### Layout
```text
03_deploy/
  service/recognizer.py   loads the model, validates audio, predicts
  service/api.py          FastAPI routes and metrics
  space/                  app.py, requirements.txt, README.md with the Space settings
  scripts/                export_onnx.py, benchmark.py, publish.py
  tests/
  Dockerfile, requirements.txt (pinned), README.md
.github/workflows/deploy-ci.yml
```

### Recognizer
- Reuses `data.py` and `predictors.py` unchanged: load, trim, int16 rounding, final model, temperature.
- Loads the encoder at startup, not on the first request. The encoder revision is pinned.
- Model source: a local `MODEL_DIR`, or `MODEL_REPO` plus a pinned `MODEL_REVISION`.
- Required files: `config.json`, `results/final_model.json`, `results/wav2vec2-base_improved_head.pt`.
- Loudness matching is left out of the API and stays off in the demo, so there is one behaviour to test.

### API
`POST /predict` takes one audio file:

```json
{"emotion": "angry", "confidence": 0.61, "low_confidence": false,
 "probabilities": {"neutral": 0.02, "calm": 0.01, "...": 0.0}, "speech_seconds": 2.1, "model_version": "<revision>"}
```

- `low_confidence` is true below 0.4, as in the current demo.
- Limits: 10 MB and 30 s of audio. Too large returns 413; unreadable, silent, too long or under 0.5 s of speech returns
  422 with a clear message.
- Uploads go to a temporary file that is deleted on success and on failure.
- One prediction runs at a time per process, so CPU threads do not compete.
- `GET /health` returns 200 only once the model is loaded.

### Monitoring
- `GET /metrics` in Prometheus format: requests by status, latency histogram, predicted emotion count, confidence
  histogram, low-confidence count.
- One JSON log line per request: request id, status, latency, speech length, emotion, confidence. No audio, file name or
  IP address in our log line; the server's own access log is turned off.

### Demo
- Microphone or upload, probabilities, disclaimer, and links to the repo and model card.
- The predict function uses `@spaces.GPU` with a short duration. When quota runs out, the page explains that instead of
  showing a raw error.
- No example clips from RAVDESS and no recordings of people.

### Tests and CI
- Tests build a tiny random wav2vec2 and head in a temporary folder and use synthetic audio, so no download is needed.
- Covered: same probabilities as the existing `EmotionRecognizer` (within 1e-5), response shape, each error case, temporary
  file deletion, metrics, and `/health` before and after loading.
- CI on push and pull request: run the tests, build the image, start it with the tiny model, then call `/health` and
  `/predict`.
- The Space is deployed by a manually triggered workflow using an `HF_TOKEN` secret that the owner adds.

### Performance
- Compare PyTorch, ONNX Runtime, and ONNX with dynamic int8 quantisation on the same CPU and thread count.
- Report median and p95 latency, peak memory, model size, validation macro-F1 and agreement with PyTorch.
- Rule: use the fastest option whose validation macro-F1 is at most 0.01 below PyTorch. With 120 validation clips that is
  about one clip, so agreement is reported too. If none qualifies, PyTorch stays and the result is still written up.
- Test macro-F1 is reported once, for the chosen option only.
- The 833 ms figure came from Colab, so the baseline is measured again on the benchmark machine.
- The faster backend serves the API only; the Space keeps PyTorch on ZeroGPU.

## Order of work
1. Recognizer and tests
2. API, metrics and logs
3. Docker and CI
4. Demo: publish the model, then the Space
5. Benchmark and backend choice
6. README, model card link, `SPEC.md`, `DECISIONS.md`, `PLAN.md`

## Owner's actions
- Provide the three model files and `results/predictions.csv` (for the 30-clip check) from Drive, before step 4.
- Have a Hugging Face account that meets the ZeroGPU conditions, and add the `HF_TOKEN` secret.
- Approve each first publication: the model repo, then the Space.

## Done when
- CI is green, including the container smoke test.
- A signed-out visitor can open the Space and get a prediction.
- With the real model, the service agrees with step 8 on all 30 clips used by the step 10 check.
- The benchmark table is in `03_deploy/README.md`, including results that did not help.

## Left to the builder
Exact dependency versions within the limits above, histogram buckets, base image, and test file layout.
