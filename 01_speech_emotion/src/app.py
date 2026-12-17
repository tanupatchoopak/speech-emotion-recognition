"""Gradio demo: record or upload speech, get the emotion probabilities of the final model (step 8).

In Colab: run the step 10 notebook.
Locally:  python src/app.py --cache path/to/speech_emotion
          (a folder with config.json and results/, e.g. downloaded from Google Drive)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import EMOTIONS, SR, LogMel, as_cached, load_audio, trim_silence   # noqa: E402
from predictors import apply_temperature, load_final               # noqa: E402

DISCLAIMER = (
    "**Learning project, not a diagnostic tool.** Trained on 24 professional actors reading two English sentences. "
    "It recognises *acted* emotion in short clips, works worse on everyday speech, and must not be used to judge "
    "real people (for example in hiring, school or health decisions). Audio is processed in this session and not stored."
)
MIN_SECONDS = 0.5
LOW_CONFIDENCE = 0.4
DEFAULT_TARGET_DB = -20.0


def speech_db(w: torch.Tensor, frame: int = 400, hop: int = 160) -> float:
    """Average level (dB) of the loud frames, as in step 9."""
    frames = w[0].unfold(0, frame, hop) if w.shape[-1] >= frame else w[0][None]
    db = 20 * torch.log10(frames.pow(2).mean(1).sqrt() + 1e-8)
    return db[db > db.max() - 35].mean().item()


class EmotionRecognizer:
    """Same pipeline as the evaluation: load -> 16 kHz mono -> trim silence -> final model -> temperature."""

    def __init__(self, cache: Path, device=None):
        cache = Path(cache)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = json.loads((cache / "config.json").read_text())
        self.predictor, self.final = load_final(cache / "results", self.config, self.device)
        self.temperature = self.final["temperature"]
        self.logmel = LogMel(self.config["sr"], self.config["n_fft"], self.config["hop_length"], self.config["n_mels"])

        # Loudness matching: on by default only if it helped on your own recordings in step 9
        self.target_db, self.normalize_default = DEFAULT_TARGET_DB, False
        own_eval = cache / "results" / "own_eval.json"
        if own_eval.exists():
            ev = json.loads(own_eval.read_text())
            self.target_db = ev.get("audio_medians", {}).get("RAVDESS", {}).get("speech_db", DEFAULT_TARGET_DB)
            if "own_macro_f1_loudness_matched" in ev:
                self.normalize_default = ev["own_macro_f1_loudness_matched"] > ev["own_macro_f1"]

    def predict(self, path, normalize_loudness: bool):
        """Returns ({emotion: probability}, markdown text, matplotlib figure or None)."""
        if path is None:
            return {}, "Record or upload a clip first.", None
        w = as_cached(trim_silence(load_audio(path, SR)))   # int16 rounding, as in training and step 8
        seconds = w.shape[-1] / SR
        if seconds < MIN_SECONDS:
            return {}, f"Only {seconds:.1f} s of speech found. Please speak for 2–4 seconds.", None
        if normalize_loudness:
            w = as_cached(w * 10 ** ((self.target_db - speech_db(w)) / 20))

        probs = apply_temperature(self.predictor.predict_proba([w]), self.temperature)[0]
        result = {e: float(p) for e, p in zip(EMOTIONS, probs)}
        top = max(result, key=result.get)
        lines = [f"**Prediction:** {top} ({result[top]:.0%})",
                 f"Model: {self.final['model']} · speech length {seconds:.1f} s"
                 + (" · loudness matched" if normalize_loudness else "")]
        if result[top] < LOW_CONFIDENCE:
            lines.append("⚠️ Low confidence: the model is unsure about this clip.")
        if seconds > self.config["max_seconds"] * 1.5:
            lines.append(f"Note: the model was trained on clips of about {self.config['max_seconds']:.1f} s.")
        return result, "\n\n".join(lines), self.spectrogram(w)

    def spectrogram(self, w):
        m = self.logmel(w)[0].numpy()
        fig, ax = plt.subplots(figsize=(7, 2.6))
        ax.imshow(m, origin="lower", aspect="auto", cmap="magma", extent=[0, w.shape[-1] / SR, 0, m.shape[0]])
        ax.set_xlabel("time (s)"); ax.set_ylabel("mel bin"); ax.set_title("Log-mel spectrogram (after trimming)")
        fig.tight_layout()
        plt.close(fig)
        return fig


def build_demo(recognizer: EmotionRecognizer):
    import gradio as gr

    with gr.Blocks(title="Speech emotion recognition") as demo:
        gr.Markdown("# Speech emotion recognition\nSay a short sentence (2–4 s) with an emotion, "
                    "for example *\"Kids are talking by the door\"* in an angry voice.")
        gr.Markdown(DISCLAIMER)
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your voice")
                normalize = gr.Checkbox(value=recognizer.normalize_default,
                                        label="Match loudness to the training data")
                button = gr.Button("Recognise emotion", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=len(EMOTIONS), label="Emotion probabilities (calibrated)")
                info = gr.Markdown()
        plot = gr.Plot(label="What the model hears")
        button.click(recognizer.predict, inputs=[audio, normalize], outputs=[label, info, plot])
    return demo


if __name__ == "__main__":
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", required=True, help="folder with config.json and results/")
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    args = parser.parse_args()
    build_demo(EmotionRecognizer(args.cache)).launch(share=args.share)
