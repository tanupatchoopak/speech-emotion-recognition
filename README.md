# ML Learning Project (Python + PyTorch, 72 hours)

Goal: practice ML end to end, from collecting data and preparing a dataset to training models yourself and evaluating them.

## Layout

```
00_warmup_mnist/        Warm-up exercise (about 1.5 hours)
  mnist_pytorch.ipynb   Hand-written training loop + testing on your own handwriting
  my_digits/            Your own digit images (file name starts with the true digit, e.g. 3_a.png)
01_speech_emotion/      Main project: speech emotion recognition (see the README inside)
```

## Opening a notebook in Colab

1. Go to https://colab.research.google.com → File → Upload notebook → pick the `.ipynb` file
2. Runtime → Change runtime type → **T4 GPU** (MNIST runs on CPU too, GPU is just faster)
3. Runtime → Run all

Colab already has everything installed (torch, torchvision, torchaudio, matplotlib).
To run locally: `pip install -r requirements.txt`

## Plan

The hour-by-hour plan is in [01_speech_emotion/README.md](01_speech_emotion/README.md).
