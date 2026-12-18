# Thai Speech Emotion Recognition (THAI SER)

A follow-up experiment to [../01_speech_emotion](../01_speech_emotion): the same pipeline ideas on Thai speech, in one
notebook, [thai_ser.ipynb](thai_ser.ipynb).

**Input:** a Thai speech clip. **Output:** one of 5 emotions: neutral, angry, happy, sad, frustrated.

## Data

[THAI SER v1](https://github.com/vistec-AI/dataset-releases/releases/tag/v1), AI Research Institute of Thailand
(AIResearch) with VISTEC and depa, in cooperation with Chulalongkorn University; sponsored by AIS. 200 professional
actors, 27,854 utterances, 41.6 hours. License: **CC BY-SA 4.0** (attribution, share-alike).

This notebook uses a subset to stay within Colab and Google Drive limits:

- **Studios 1–20** (`studio1-10.zip`, `studio11-20.zip`, about 3 GB): 40 actors, about 5,700 utterances, scripted
  sentences and improvised dialogue
- **One microphone per utterance:** the condenser microphone (`con`), the recording the labels refer to
- **Labels:** majority vote of 3–8 crowd annotators; utterances with no majority (`None`) are dropped

The audio is downloaded to the Colab disk only. Results and the feature cache go to
`MyDrive/speech_emotion/thai_ser/` on Google Drive.

## Split: random by utterance

Train / validation / test = 80 / 10 / 10, random, stratified by emotion, seed 0. Gender and speaker are ignored by
choice. Every utterance is used once (one microphone), so no recording is in two splits, but **the same actors are in
train and test**. The scores therefore describe voices the model has heard before and are higher than you should expect
for new speakers (in the RAVDESS project a per-file split added about 0.12 macro-F1).

## Models

1. MFCC statistics + logistic regression (baseline)
2. Frozen `facebook/wav2vec2-base`: mean-pooled hidden states of every layer, logistic regression on the best layer
   (chosen on validation). On a GPU, try a Thai encoder such as `airesearch/wav2vec2-large-xlsr-53-th` by changing
   `MODEL`.

Evaluation: macro-F1 with a bootstrap 95% interval, accuracy, per-emotion F1, scripted vs improvised, and high vs low
annotator agreement.

## Results (first run, Colab CPU, 2026-12-17)

5,713 con-mic files; 318 with no majority label dropped, leaving 5,395 clips from 40 actors (train 4,316 / val 539 /
test 540). All 40 test actors are also in train.

| Model | Val macro-F1 | Test macro-F1 [95% CI] | Test accuracy |
|---|---|---|---|
| MFCC + LogReg | 0.567 | 0.564 [0.521, 0.604] | 0.574 |
| wav2vec2-base, layer 0 + LogReg | 0.669 | **0.645** [0.603, 0.682] | 0.644 |

| Test F1 | neutral | angry | happy | sad | frustrated | scripted | improvised | agreement ≥0.75 | agreement <0.75 |
|---|---|---|---|---|---|---|---|---|---|
| MFCC | 0.695 | 0.609 | 0.551 | 0.503 | 0.460 | 0.615 | 0.506 | 0.644 | 0.462 |
| wav2vec2 | 0.727 | 0.720 | 0.681 | 0.618 | 0.475 | 0.675 | 0.606 | 0.762 | 0.494 |

- **Best layer is 0** (the CNN feature output) on validation, 0.669; the transformer layers score 0.621–0.658. The
  English-pretrained encoder adds little emotion-specific signal for Thai beyond the low-level acoustics.
- **Frustrated is the hardest** (F1 about 0.47): about one in five frustrated clips is predicted neutral
  (both models).
- **Clips the annotators agreed on are much easier** (0.76 vs 0.49), so part of the error is label ambiguity, not the
  model.
- Remember the split caveat above: these are scores on voices seen in training.

Full numbers: `MyDrive/speech_emotion/thai_ser/thai_ser_results.json` and `thai_ser_test_predictions.csv`.

## New speakers: split by actor (notebook section 10, Colab CPU, 2026-12-18)

5-fold cross-validation on all 5,395 clips, every clip predicted once. **Actor split:** `StratifiedGroupKFold`, 8 test
actors per fold, none of them in training. **Random split:** the same protocol with `StratifiedKFold` by utterance, for
a like-for-like comparison. The wav2vec2 layer is chosen per fold on an inner validation split (1/8 of the training
data, same scheme). The 95% interval bootstraps actors (1,000 resamples).

| Macro-F1 [95% CI] | Random split (heard voices) | Actor split (new voices) | Gap |
|---|---|---|---|
| MFCC + LogReg | 0.551 [0.531, 0.569] | 0.513 [0.492, 0.534] | 0.037 |
| wav2vec2-base + LogReg | 0.657 [0.640, 0.674] | **0.605** [0.584, 0.627] | 0.052 |

| Actor split, F1 | neutral | angry | happy | sad | frustrated | scripted | improvised | agreement ≥0.75 | agreement <0.75 |
|---|---|---|---|---|---|---|---|---|---|
| MFCC | 0.618 | 0.580 | 0.541 | 0.454 | 0.374 | 0.538 | 0.484 | 0.583 | 0.405 |
| wav2vec2 | 0.650 | 0.683 | 0.669 | 0.554 | 0.470 | 0.644 | 0.572 | 0.684 | 0.486 |

- **The realistic score for a new speaker is about 0.61** (wav2vec2), 0.05 below the shared-actor split. The gap is
  smaller than RAVDESS's 0.12: with 40 actors and more varied speech, the model learns less from individual voices.
- Per fold (8 new actors each), wav2vec2 scores 0.58–0.64. Per actor it ranges from 0.45 to 0.74 (median 0.59), so a
  single new speaker can get a much worse model than the average.
- **Sad drops most** for new voices (0.65 → 0.55): what sounds sad depends on the speaker's normal voice.
- The chosen layer varies by fold (1, 4, 4, 5, 8), unlike the single random split (layer 0). Layer choice is noisy here;
  the middle layers are about as good as the first.

Full numbers: `MyDrive/speech_emotion/thai_ser/thai_ser_actor_split.json` and
`thai_ser_actor_split_predictions.csv`.
