# ML Learning Project (Python + PyTorch, 72 hours)

Goal: practice ML end to end, from collecting data and preparing a dataset to training models yourself and evaluating them.

## Layout

```
00_warmup_mnist/        Warm-up exercise (about 1.5 hours)
  mnist_pytorch.ipynb   Hand-written training loop + testing on your own handwriting
  my_digits/            Your own digit images (file name starts with the true digit, e.g. 3_a.png)
01_speech_emotion/      Main project: speech emotion recognition on RAVDESS (see the README inside)
02_thai_ser/            Follow-up: Thai speech emotion recognition on THAI SER (see the README inside)
03_deploy/              Serving: prediction API in Docker, tests, CI and a Gradio demo (see the README inside)
```

## Opening a notebook in Colab

1. Go to https://colab.research.google.com → File → Upload notebook → pick the `.ipynb` file
2. Runtime → Change runtime type → **T4 GPU** (MNIST runs on CPU too, GPU is just faster)
3. Runtime → Run all

Colab already has everything installed (torch, torchvision, torchaudio, matplotlib).
To run locally: `pip install -r requirements.txt`

## Plan

The hour-by-hour plan is in [01_speech_emotion/README.md](01_speech_emotion/README.md).

## Data and license

This repository contains code, notebooks and documentation only. No audio, datasets or trained models are included.

The speech emotion project uses the **RAVDESS** dataset: Livingstone, S. R., & Russo, F. A. (2018). *The Ryerson
Audio-Visual Database of Emotional Speech and Song (RAVDESS)*. PLoS ONE 13(5): e0196391.
https://doi.org/10.1371/journal.pone.0196391. The data is available from [Zenodo](https://zenodo.org/records/1188976)
under **CC BY-NC-SA 4.0**:

- **Non-commercial use only.** Do not use the data, or models trained on it, commercially.
- **Attribution.** Cite the paper above when you share results.
- **Share-alike.** Anything derived from the data (features, trained models, result files with per-clip
  predictions) that you share must use the same license.

The notebooks download RAVDESS themselves; it is not redistributed here. Recordings of your own voice
(`01_speech_emotion/my_recordings/`) are kept out of the repository.

The Thai experiment in `02_thai_ser/` uses **THAI SER** (AIResearch, VISTEC, depa, Chulalongkorn University;
https://github.com/vistec-AI/dataset-releases/releases/tag/v1) under **CC BY-SA 4.0**: attribution and share-alike
apply; it is downloaded by the notebook and not redistributed here.
