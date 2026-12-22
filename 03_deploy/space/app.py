"""Public demo on Hugging Face Spaces (ZeroGPU). Locally: MODEL_DIR=... python 03_deploy/space/app.py"""
import spaces  # must be imported before torch  # noqa: I001

import json
import logging
import os
import sys
from pathlib import Path

import gradio as gr
import torch

HERE = Path(__file__).resolve().parent
if not (HERE / "service").exists():         # running from the repository, not from the published Space
    sys.path.insert(0, str(HERE.parent))
from service.audio import MAX_BYTES, AudioError, load_speech  # noqa: E402
from service.recognizer import recognizer_from_env  # noqa: E402
from service.text import DISCLAIMER  # noqa: E402

REPO = "https://github.com/tanupatchoopak/speech-emotion-recognition"
QUOTA = ("You have reached the daily GPU limit that Hugging Face sets for free demos. "
         "It resets 24 hours after your first use. Signed-in visitors get a higher limit.")
BUSY = "The GPU is busy. Please try again in a minute."
DELETE_CACHE = (600, 600)       # seconds: how often to look, and the age at which uploads are deleted
LAUNCH = {"max_file_size": MAX_BYTES}

model_ref = HERE / "model_ref.json"
if model_ref.exists():
    ref = json.loads(model_ref.read_text())
    os.environ.setdefault("MODEL_REPO", ref["repo"])
    os.environ.setdefault("MODEL_REVISION", ref["revision"])
recognizer = recognizer_from_env("cuda" if torch.cuda.is_available() else "cpu")


@spaces.GPU(duration=10)
def infer(wave):
    return recognizer.predict_wave(wave)


def recognise(path):
    """Returns ({emotion: probability}, text)."""
    if path is None:
        return {}, "Record or upload a clip first."
    try:
        p = infer(load_speech(Path(path)))
    except AudioError as e:
        return {}, str(e)
    except Exception as e:
        # by name, because the module that defines these errors is not public API
        kind = type(e).__name__
        if kind == "ZeroGPUQuotaExceeded" or "quota" in str(e).lower():
            return {}, QUOTA
        if kind == "ZeroGPUQueueTimeout":
            return {}, BUSY
        logging.exception("prediction failed")
        return {}, "The demo could not process this clip. Please try again."
    text = f"**Prediction:** {p.emotion} ({p.confidence:.0%}) · {p.speech_seconds:.1f} s of speech"
    if p.low_confidence:
        text += "\n\nLow confidence: the model is unsure about this clip."
    return p.probabilities, text


def build_demo():
    with gr.Blocks(title="Speech emotion recognition", delete_cache=DELETE_CACHE) as demo:
        gr.Markdown("# Speech emotion recognition\nSay a short English sentence (2–4 s) with an emotion, "
                    "for example *\"Kids are talking by the door\"* in an angry voice.")
        gr.Markdown(DISCLAIMER + " Temporary copies of uploads are deleted within about 20 minutes.")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your voice")
                button = gr.Button("Recognise emotion", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=8, label="Emotion probabilities")
                info = gr.Markdown()
        gr.Markdown(f"[Code]({REPO}) · [Model card: scores, limits and data]"
                    f"({REPO}/blob/main/01_speech_emotion/MODEL_CARD.md)")
        button.click(recognise, inputs=audio, outputs=[label, info])
    return demo


if __name__ == "__main__":
    build_demo().launch(**LAUNCH)
