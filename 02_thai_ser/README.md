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
