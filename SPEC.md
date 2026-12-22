# SPEC — speech emotion recognition (72-hour learning project)

## Scope
- An end-to-end PyTorch learning project in Google Colab: MNIST warm-up (`00_warmup_mnist/`), then speech emotion
  recognition on RAVDESS speech (`01_speech_emotion/`): 8 emotions from a short clip.
- One notebook per step, 01 and 03–10 (step 2 is recording by hand); the step plan and recording protocol live in
  [01_speech_emotion/README.md](01_speech_emotion/README.md).
- Shared code in `01_speech_emotion/src/`; the finished results summary is
  [01_speech_emotion/MODEL_CARD.md](01_speech_emotion/MODEL_CARD.md).
- Serving code in `03_deploy/`: an API in Docker, tests, CI and a Hugging Face demo. Design:
  [docs/superpowers/specs/2026-12-22-speech-emotion-deploy-design.md](docs/superpowers/specs/2026-12-22-speech-emotion-deploy-design.md).
- Persistent Colab state (data, caches, `results/`, `src/`, own recordings) lives on Google Drive in
  `MyDrive/speech_emotion/`, never in this repository.

## Invariants
- **Speaker-independent split:** train actors 1–20, validation 21–22, test 23–24. No speaker in two splits.
- Everything learned from data (normalisation, clip length, model and hyperparameter choice, temperature) comes from
  train/validation only; test is for final reporting.
- Main metric is macro-F1 (neutral has half as many clips); test results carry a bootstrap 95% CI.
- The demo (`src/app.py`) uses exactly the evaluation pipeline: step 10 asserts 30/30 agreement with step 8.
- Each `src/*.py` is embedded in a notebook through a `%%writefile` cell; the two must stay identical
  (see [GOTCHAS.md](GOTCHAS.md)).
- `03_deploy/` imports `src/` and never changes it; a test checks that it gives the same probabilities as `src/app.py`.
- The service never stores audio or logs audio, file names or client addresses.
- Project files are in English.
- No audio, datasets, caches, trained models or notebook outputs in git (RAVDESS is CC BY-NC-SA 4.0; own recordings are
  personal). See the root [README.md](README.md) § Data and license.

## Out of scope
- Any real-world use of the model on people (the model card's "Not intended for" section).
- Full fine-tuning of wav2vec2, more speakers or Thai speech: possible follow-up projects, not this one.
