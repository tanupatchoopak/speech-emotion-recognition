# PLAN — current state and next work

_The current state only, not a log. Over ~200 lines: move finished entries to `docs/archive/PLAN-<date>.md` and leave a pointer._

## Current checkpoint (2026-12-30)
The learning project is finished; deployment (D-009) is merged to `main`, with the model published and the demo pending: all steps (0, 1, 3–10 as notebooks, 2 as recordings) have been run in Colab.

- **Final model:** wav2vec2 head improved (frozen wav2vec2-base, layer-mean features, trained head), T = 0.80.
  Test macro-F1 0.725 [0.635, 0.800]; baseline 0.585, CNN 0.55–0.59. Full numbers in
  [01_speech_emotion/MODEL_CARD.md](01_speech_emotion/MODEL_CARD.md) (no TODOs).
- **Last Colab reruns (2026-12-17, CPU runtime):** steps 4, 6, 8, 9, 10 in one session. Step 10 checks: (a) 30/30,
  (b) 30/30 agreement with step 8; model card 0 TODO. Final model unchanged (val 0.824, test 0.725).
- **Robustness (step 10, CPU):** latency 833 ms end to end (p95 1531), 759 ms model only, clips ~2 s. Test macro-F1
  under noise: babble 0.644 / 0.461 / 0.402 / 0.317 and white 0.541 / 0.343 / 0.277 / 0.113 at 20 / 10 / 5 / 0 dB.
- **Error analysis:** 31 mistakes; causes model 26, weak acting 3, similar pair 1, ambiguous 1, own audio 3.
- **Demo:** Gradio app ran in Colab (CPU); a user trial with an acted fearful clip was predicted fearful 61%.
  Not recorded in the model card (one clip).
- **Local tests** (synthetic data, a local venv outside the repo): steps 9 and 10 test scripts pass with no Pandas
  warning (2026-12-17).
- **THAI SER follow-up (D-007, D-008):** first Colab run (CPU, 2026-12-17, about 2 h): wav2vec2-base layer 0 test
  macro-F1 0.645 [0.603, 0.682], MFCC 0.564, with actors shared across splits. Actor-grouped 5-fold CV (2026-12-18,
  about 13 min from cached features): new speakers 0.605 [0.584, 0.627] vs 0.657 random split; MFCC 0.513 vs 0.551.
  Numbers in [02_thai_ser/README.md](02_thai_ser/README.md).
  Chart page (private claude.ai artifact, Thai, 2026-12-18): https://claude.ai/artifact/6DzX3zb9LwS5bW9fEV331V ;
  data checks, scores with CIs, confusion matrices in %, per-actor scores. Its CSVs were built from
  `MyDrive/speech_emotion/thai_ser/thai_ser_actor_split_predictions.csv` and `split.csv`.
- **Deployment (2026-12-30):** API, Docker image, demo page, ONNX backends and benchmark are in
  [03_deploy/](03_deploy/README.md). Checked with the real model: 30/30 parity, and the benchmark chose ONNX (D-010).
  Local copies of the model, ONNX files and RAVDESS are in `~/.cache/ser-deploy/`, outside the repo.
  The model is public at [Uriel13/speech-emotion-wav2vec2](https://huggingface.co/Uriel13/speech-emotion-wav2vec2) (revision in the 03_deploy README);
  the Space is not.
- **Blocked:** the public Space. The owner's Hugging Face account was created on 2026-12-30, and a free ZeroGPU Space
  needs an account older than 30 days, so 2027-01-30 at the earliest.
- **Not verified:** step 5 (CNN) after its last code change (own-F1 definition, seed-0 reuse); tested locally only.

## Next
1. Publish ([plan](docs/superpowers/plans/2026-12-22-speech-emotion-deploy.md), task 4 steps 7–8): the Space, from
   2027-01-30. Needs from the owner: a yes before publication, and the `HF_TOKEN` GitHub secret (a write token) for the
   `deploy-space` workflow. Done means a public Space that works signed out.
2. Rerun step 5 in Colab when a GPU is available (CPU: >12 min per epoch, 60 epochs × 3 seeds). Done means
   `results/cnn.json` has the new own-F1 definition and the CNN numbers in the card are rechecked.

## Later / ideas
- Optional: add notes from more demo trials (several emotions, loudness matching on/off) to the model card's own
  recordings section.
- Follow-up project ideas: noise augmentation in training, full wav2vec2 fine-tuning, speaker-grouped
  cross-validation, more speakers. THAI SER: a Thai encoder (e.g. `airesearch/wav2vec2-large-xlsr-53-th`) on a GPU,
  scored with the actor split (D-008).
