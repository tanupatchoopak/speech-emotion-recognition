# Speech Emotion Recognition

**Input:** a short speech clip (about 3–4 seconds)
**Output:** the speaker's emotion

## Data

**RAVDESS (speech part)** from [Zenodo](https://zenodo.org/records/1188976)
- 1,440 files from 24 actors (12 male, 12 female), North American English
- 8 emotions: neutral, calm, happy, sad, angry, fearful, disgust, surprised
- Every actor says the same 2 sentences, at normal and strong intensity, twice each
- License: CC BY-NC-SA 4.0 (learning and other non-commercial use)

**Your own recordings:** see step 2 below. They are kept as an out-of-domain test set.

## Ground rule for the whole project

**Split by speaker (speaker-independent split).** Each speaker belongs to exactly one of train, val or test.
A random per-file split lets the model memorise voices and reports accuracy that is too high.

| Split | Actors |
|---|---|
| train | 1–20 |
| val | 21, 22 |
| test | 23, 24 |

## 72-hour plan

The plan assumes about 9–10 hours of real work per 24-hour block; the rest is for breaks and sleep.
If time runs short, drop the tasks marked *(optional)* first.

### Block 1 (hours 0–24): data
| Step | Task | Time | Files |
|---|---|---|---|
| 0 | MNIST warm-up *(optional if you can already write a training loop)* | 1.5 h | `../00_warmup_mnist/` |
| 1 | EDA: listen, look at spectrograms, compare acoustic features, fix the split | 2 h | `notebooks/01_eda.ipynb` |
| 2 | Record your own voice (see below) | 1.5 h | `my_recordings/` |
| 3 | Preprocessing: resample to 16 kHz, trim silence, fixed length, log-mel, `Dataset` | 2.5 h | `notebooks/03_preprocessing.ipynb`, `src/data.py` |
| 4 | Baseline: MFCC statistics + Logistic Regression, plus a speaker-leakage check | 1 h | `notebooks/04_baseline.ipynb` |

### Block 2 (hours 24–48): models
| Step | Task | Time | Files |
|---|---|---|---|
| 5 | Your own CNN on log-mel spectrograms, with a hand-written training loop | 3.5 h | `notebooks/05_cnn.ipynb`, `src/models.py`, `src/train.py` |
| 6 | Pretrained: frozen wav2vec2 as a feature extractor + a small trained head (no full fine-tune) | 3 h | `notebooks/06_wav2vec2.ipynb`, `src/pretrained.py` |
| 7 | Ablation: SpecAugment, class weights, label smoothing (CNN and wav2vec2 head), chosen by val | 2 h | `notebooks/07_improve.ipynb`, `src/augment.py` |

### Block 3 (hours 48–72): evaluation and wrap-up
| Step | Task | Time | Files |
|---|---|---|---|
| 8 | Evaluation of all models: Macro-F1 with bootstrap CIs, paired comparison, per-class, gender/intensity, calibration; picks the final model | 2 h | `notebooks/08_evaluation.ipynb`, `src/predictors.py` |
| 9 | Your own recordings vs every model (distribution shift, loudness check) + error analysis (an acoustic first pass, then listening) | 2 h | `notebooks/09_own_recordings.ipynb` |
| 10 | Gradio demo (microphone or upload) + auto-filled model card | 2.5 h | `notebooks/10_demo.ipynb`, `src/app.py` |
| | Buffer for surprises | 2 h | |

## Step 2: recording your own data

1. **Speakers:** you and 1–2 friends. **Ask for consent** first and use the recordings only for this project.
2. **Sentence:** the RAVDESS sentence "Kids are talking by the door".
3. **Emotions:** all 8, twice each (16 files per person).
4. **Recording:** a quiet room, a phone or computer microphone about 20 cm from your mouth. Save as `.wav` if you can.
   `.mp3` is read directly; formats soundfile cannot read (such as `.m4a`) are converted with ffmpeg, which Colab
   already has. Online recorders often apply noise suppression and compression, which changes the voice: note what you used.
5. **File names:** `<speaker>_<emotion>_<take>.<ext>`, e.g. `p01_angry_1.wav`. To replace a recording, save over it with
   the same name: the caches notice the new content and rebuild.
6. *(optional)* **Check the labels:** shuffle the files, have a friend listen without knowing the intended emotion and guess it, then compute **Cohen's kappa**.
   That number is a "ceiling": it shows how hard the task is even for people.
7. Upload the files to `MyDrive/speech_emotion/my_recordings/` on Google Drive so the notebooks can find them.
