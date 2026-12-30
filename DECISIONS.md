# DECISIONS (append-only)

_Supersede an entry by adding a new one that references it; never edit an old entry's text. The only change to an old entry is a `> Superseded by D-NNN (<date>): ...` or `> Update <date>: ...` line under its heading. Add every entry to the index._

## Index
- D-001 — 2026-12-17 — Speaker-independent split
- D-002 — 2026-12-17 — Macro-F1 as the main metric, with bootstrap CIs
- D-003 — 2026-12-17 — Final model chosen on validation; wav2vec2 head improved
- D-004 — 2026-12-17 — Error causes from an acoustic check, not by ear
- D-005 — 2026-12-17 — Demo rounds audio to int16 like the cache
- D-006 — 2026-12-17 — Public GitHub repo with code only
- D-007 — 2026-12-17 — THAI SER experiment: random split by utterance, studios 1–20, con mic
- D-008 — 2026-12-18 — THAI SER: actor-grouped 5-fold CV for new-speaker scores
- D-009 — 2026-12-22 — Deployment: free Hugging Face Gradio Space, API and Docker in the repo
- D-010 — 2026-12-30 — ONNX (not int8) is the CPU backend to use

## D-001 — 2026-12-17 — Speaker-independent split
Status: accepted
Decision: train actors 1–20, validation 21–22, test 23–24; no actor in two splits.
Rationale: every actor reads the same two sentences, so a per-file split lets the model memorise voices. Step 4's
leakage check measured +0.118 macro-F1 from a per-file split. Cost: the test set is 2 speakers (120 clips), so CIs are wide.
Evidence: `01_speech_emotion/notebooks/04_baseline.ipynb`, `01_speech_emotion/README.md`.

## D-002 — 2026-12-17 — Macro-F1 as the main metric, with bootstrap CIs
Status: accepted
Decision: rank and report models by macro-F1; report accuracy alongside; test scores get a bootstrap 95% CI and a
paired comparison.
Rationale: neutral has half as many clips as the other emotions; macro-F1 weights every emotion equally and exposes
collapse to one class (white noise at 0 dB: 0.113).
Evidence: `01_speech_emotion/notebooks/08_evaluation.ipynb`.

## D-003 — 2026-12-17 — Final model chosen on validation; wav2vec2 head improved
Status: accepted
Decision: step 8 ranks models by mean validation macro-F1 over training seeds and writes `results/final_model.json`;
steps 9 and 10 load it. Result: wav2vec2 head improved (config E), T = 0.80 from temperature scaling on validation.
Rationale: test must not drive the choice. The runner-up (plain wav2vec2 head) is 0.013 behind on validation (about 2
clips), so `too_close_to_call` is true and the card says so.
Consequences: single-run test scores vary by about ±0.03–0.05 (seeds, and CPU vs GPU retraining moved the plain head's
test score 0.771 → 0.724), so small gaps between models are not meaningful.
Evidence: `results/final_model.json`, `results/evaluation.json` (Drive), `01_speech_emotion/MODEL_CARD.md`.

## D-004 — 2026-12-17 — Error causes from an acoustic check, not by ear
Status: accepted
Decision: step 9 labels each error's cause by comparing loudness, F0, spectral centroid and duration with the same
actor's clips of the true and predicted emotion. A cause whose `cause_basis` does not start with "acoustic" (for example
one set by listening) is kept on rerun.
Rationale: the assistant cannot listen to audio; the rule is repeatable. Main finding: most errors are the model's
(26 of 31), many actor-23 clips predicted as surprised.
Evidence: `01_speech_emotion/notebooks/09_own_recordings.ipynb` sections 8–9, `results/error_analysis.csv`.

## D-005 — 2026-12-17 — Demo rounds audio to int16 like the cache
Status: accepted
Decision: `data.as_cached` rounds waveforms to int16 in the demo and in step 9's loudness matching, as the step 3
cache does.
Rationale: without it, 3 of 30 clips with near-tied top emotions flipped between the demo and step 8.
Evidence: `01_speech_emotion/src/data.py`, `01_speech_emotion/notebooks/10_demo.ipynb` section 2 (30/30 asserted).

## D-006 — 2026-12-17 — Public GitHub repo with code only
Status: accepted
Decision: publish the `llm` folder as a public repo with code, notebooks (no outputs) and docs; keep data, audio,
caches, models and own recordings out (`.gitignore`). README § Data and license states the RAVDESS license.
Rationale: RAVDESS is CC BY-NC-SA 4.0; own recordings are personal data.
Evidence: commits 664652d, 55f29c2; `.gitignore`, `README.md`.

## D-007 — 2026-12-17 — THAI SER experiment: random split by utterance, studios 1–20, con mic
Status: accepted
Decision: a separate experiment in `02_thai_ser/` on THAI SER v1. Split randomly 80/10/10 by utterance, stratified by
emotion, ignoring speaker and gender (the user's explicit choice; it departs from D-001). Use studios 1–20 only and the
condenser (`con`) microphone file of each utterance; label = crowd majority vote, `None` dropped.
Rationale: the user asked for a random per-file split without gender separation. Studio utterances are recorded by
2–3 microphones at once, so a split over all files would put copies of one recording in train and test; one microphone
per utterance avoids that (the labels are keyed by the `con` file). Studios 1–20 (about 3 GB) fit Colab and a free
Drive. Shared actors make the scores optimistic for new speakers; the notebook and README say so.
Evidence: `02_thai_ser/thai_ser.ipynb`, `02_thai_ser/README.md`; label file inspected: studios 1–20 have 5,713 labelled
utterances, 318 without a majority.

## D-008 — 2026-12-18 — THAI SER: actor-grouped 5-fold CV for new-speaker scores
Status: accepted
Decision: add section 10 to `02_thai_ser/thai_ser.ipynb`: 5-fold out-of-fold predictions with `StratifiedGroupKFold`
by actor (8 test actors per fold), plus the same protocol with `StratifiedKFold` by utterance for a like-for-like gap.
The wav2vec2 layer is chosen per fold on an inner validation split of the training data; CIs bootstrap actors. D-007's
random 80/10/10 split stays as the user's chosen headline experiment; this adds the new-speaker measure next to it.
Rationale: the user asked to separate speakers between train and test after the D-007 scores. A single actor-held-out
split would leave about 4 test actors (wide CI, like RAVDESS's 2); CV over all 40 actors uses every clip once and
reuses the cached features (minutes on CPU).
Evidence: `02_thai_ser/README.md` § New speakers; `MyDrive/speech_emotion/thai_ser/thai_ser_actor_split.json`.

## D-009 — 2026-12-22 — Deployment: free Hugging Face Gradio Space, API and Docker in the repo
Status: accepted
Decision: the public demo is a Gradio Space on ZeroGPU; the FastAPI service is built and smoke-tested in GitHub Actions
but not hosted. Rejected: Cloud Run (needs a billing card; possible later with the same image) and a paid Docker Space.
Rationale: the owner wants a free portfolio demo, and free Hugging Face accounts cannot create Docker Spaces.
Consequences: no live traffic, so monitoring exists as `/metrics` only. ONNX backends serve the API, not the Space; one is
used only if validation macro-F1 is at most 0.01 below PyTorch.
Evidence: `docs/superpowers/specs/2026-12-22-speech-emotion-deploy-design.md`, `03_deploy/README.md`.

## D-010 — 2026-12-30 — ONNX (not int8) is the CPU backend to use
Status: accepted
Decision: use `BACKEND=onnx` when serving the API on CPU. The code default stays `torch`, because the ONNX files are made
locally by `scripts/export_onnx.py` and are not published.
Rationale: on 120 validation clips ONNX was 29% faster with 120/120 equal answers. int8 was faster still but lost 0.023
macro-F1, over D-009's 0.01 limit.
Evidence: `03_deploy/README.md` § Speed on CPU.
