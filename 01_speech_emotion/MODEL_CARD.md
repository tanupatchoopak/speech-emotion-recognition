# Model card: speech emotion recognition (learning project)

## Model
- **Final model:** wav2vec2 head improved (chosen in step 8 by mean val Macro-F1 over training seeds)
- **Choice is not reliable:** wav2vec2 head (test: 0.724) was only 0.013 behind on validation, about 2 clip(s) of 120, so the two are effectively tied
- **Input:** speech audio, resampled to 16 kHz mono, silence trimmed
- **Output:** probabilities for 8 emotions: neutral, calm, happy, sad, angry, fearful, disgust, surprised
- **Calibration:** temperature scaling, T = 0.80 (fitted on validation data)
- **Other models compared:** MFCC + Logistic Regression baseline, a CNN on log-mel spectrograms, frozen wav2vec2-base + trained head

## Intended use
- Learning and demonstration of an end-to-end ML workflow
- Exploring acted emotional speech in English

## Not intended for
- Judging the real emotional state of a person, or any decision about people (hiring, education, health, security, insurance)
- Clinical or mental-health assessment
- Monitoring people without their knowledge and consent

Inferring inner feelings from the voice is scientifically contested: people express the same emotion very differently, and acted
emotion differs from real emotion. Some laws restrict emotion recognition; for example, the EU AI Act prohibits it in workplaces and
education, with narrow exceptions.

## Training and evaluation data
- **RAVDESS** speech (Livingstone & Russo, 2018; CC BY-NC-SA 4.0): 1,440 clips, 24 professional actors (12 female, 12 male),
  two neutral English sentences, North American accent, studio recordings, normal and strong intensity
- **Split by speaker:** train actors 1–20, validation 21–22, test 23–24. No speaker appears in more than one split.
- Normalisation statistics, clip length and all model choices were derived from train/validation only.

## Results (Macro-F1; test with 95% bootstrap interval)
| Model | Validation | Test [95% CI] | Test accuracy |
|---|---|---|---|
| MFCC + LogReg | 0.496 | 0.585 [0.487, 0.660] | 0.600 |
| CNN | 0.710 | 0.549 [0.444, 0.627] | 0.575 |
| CNN improved | 0.750 | 0.586 [0.496, 0.659] | 0.617 |
| wav2vec2 head | 0.804 | 0.724 [0.631, 0.801] | 0.742 |
| wav2vec2 head improved **(final)** | 0.824 | 0.725 [0.635, 0.800] | 0.742 |

Chance level is about 0.125. The test split has only 120 clips from 2 speakers, so the intervals are wide and the true
uncertainty (over speakers) is larger still.

### Final model per emotion (test F1)
| Emotion | F1 |
|---|---|
| neutral | 0.667 |
| calm | 0.750 |
| happy | 0.476 |
| sad | 0.615 |
| angry | 0.897 |
| fearful | 0.741 |
| disgust | 0.941 |
| surprised | 0.711 |

### Final model by subgroup (test Macro-F1)
| Group | Macro-F1 |
|---|---|
| gender=female | 0.803 |
| gender=male | 0.631 |
| intensity=normal | 0.633 |
| intensity=strong | 0.836 |

"Gender" here is one female and one male actor, not a population estimate.

## Out-of-domain test: own recordings
3 clips from 1 speaker(s), recorded with an online voice recorder (MP3). Final model: macro-F1 **0.000** as recorded, 0.000 with loudness matched to RAVDESS (RAVDESS test: 0.725).

## Error analysis
- own, audio: 3
- ravdess_test, ambiguous: 1
- ravdess_test, model: 26
- ravdess_test, similar pair: 1
- ravdess_test, weak acting: 3

Most test errors follow one pattern. Excited emotions (happy, angry, fearful) are pulled to *surprised* (13 of 31 errors, all from actor 23), and low-arousal or normal-intensity clips are pulled to *calm* or *neutral* (e.g. sad -> calm 5, fearful -> neutral 3). An acoustic check compared each misclassified clip with the same actor's other clips, using loudness, pitch level and range, spectral centroid and duration. 26 of the 31 clips are closer to the actor's typical delivery of the true emotion than of the predicted one, so most errors are the model's, not weak or ambiguous acting; a first pass by rules had blamed the acting or a similar emotion pair for 25. The model seems to rely on speaker-specific voice traits: one actor's excited speech reads as surprise. All three of our own recordings were predicted *calm* (online MP3 recorder with noise suppression, a different sentence, a non-actor). More speakers in training and test, recordings from varied microphones and rooms, and plain WAV recordings would address this; with only two test speakers, these patterns are themselves uncertain. (Causes have not been checked by ear, and five simple features cannot capture everything a listener hears.)

## Speed and robustness
- **Latency** on cpu (median of 30 clips of about 2.0 s): 833 ms end to end (95th percentile 1531 ms), 759 ms for the model alone
- **Noise** (test macro-F1, clean 0.725; noise added at the given signal-to-noise ratio, babble from training actors):

| SNR | babble | white |
|---|---|---|
| 20 dB | 0.644 | 0.541 |
| 10 dB | 0.461 | 0.343 |
| 5 dB | 0.402 | 0.277 |
| 0 dB | 0.317 | 0.113 |

## Limitations
- Acted emotion by professionals, two fixed sentences, one language and accent: everyday speech is much harder
- Only 24 speakers; results on new voices, microphones and rooms vary (see own recordings)
- Eight discrete categories; real emotion is often mixed, subtle or absent
- Probabilities are calibrated on RAVDESS validation data and are less reliable on other audio

## Ethical considerations
- Own recordings were made with the consent of every speaker and are used only in this project
- The demo processes audio in the session and does not store it
- RAVDESS is licensed for non-commercial use only

## How to run
Notebooks `01_eda` and `03_preprocessing` to `10_demo` in `01_speech_emotion/notebooks/` (Google Colab; step 2 is
recording, with no notebook); demo: `python src/app.py --cache <folder>`.
