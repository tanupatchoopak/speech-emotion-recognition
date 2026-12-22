"""Compare the backends on CPU: speed, memory, size and macro-F1 on the same clips.

    python scripts/benchmark.py --model-dir DIR --ravdess DIR [--split val] [--backends torch onnx onnx-int8]

Run scripts/export_onnx.py first. Each backend runs in its own process, one after another, with the same thread
count, so they do not compete. Latency is the model on an already loaded clip. Choose on validation; use
`--split test` once, for the chosen backend.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MAX_F1_DROP = 0.01
WARM_UP = 5
ENCODER_FILES = {"torch": None, "onnx": "encoder.onnx", "onnx-int8": "encoder.int8.onnx"}


def choose(results: dict[str, dict]) -> str:
    """The fastest backend whose macro-F1 is at most MAX_F1_DROP below PyTorch."""
    floor = results["torch"]["macro_f1"] - MAX_F1_DROP - 1e-9
    return min((b for b in results if results[b]["macro_f1"] >= floor), key=lambda b: results[b]["median_ms"])


def peak_memory_mb() -> float:
    import psutil
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):          # Windows
        return info.peak_wset / 1e6
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3


def run_one(args) -> dict:
    import numpy as np
    import torch
    from sklearn.metrics import f1_score

    from service.audio import load_speech
    from service.recognizer import Recognizer
    from data import build_metadata, ensure_ravdess
    torch.set_num_threads(args.threads)
    recognizer = Recognizer(args.model_dir, backend=args.worker, threads=args.threads)
    meta = build_metadata(ensure_ravdess(args.ravdess, args.ravdess / "audio"))
    meta = meta[meta["split"] == args.split]
    waves = [load_speech(p) for p in meta["path"]]
    for w in waves[:WARM_UP]:
        recognizer.predict_wave(w)
    times, predicted = [], []
    for w in waves:
        start = time.perf_counter()
        predicted.append(recognizer.predict_wave(w).emotion)
        times.append((time.perf_counter() - start) * 1000)
    file = ENCODER_FILES[args.worker]
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
            "peak_memory_mb": peak_memory_mb(), "macro_f1": float(f1_score(meta["emotion"], predicted, average="macro")),
            "encoder_mb": (args.model_dir / "onnx" / file).stat().st_size / 1e6 if file else None,
            "predicted": predicted}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--ravdess", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--backends", nargs="+", default=list(ENCODER_FILES), choices=list(ENCODER_FILES))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--worker", choices=list(ENCODER_FILES), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(run_one(args)))
        return

    print(f"{platform.processor()} | {args.threads} threads | RAVDESS {args.split}")
    common = ["--model-dir", str(args.model_dir), "--ravdess", str(args.ravdess), "--split", args.split,
              "--threads", str(args.threads)]
    results = {}
    for backend in args.backends:
        out = subprocess.run([sys.executable, __file__, *common, "--worker", backend],
                             stdout=subprocess.PIPE, text=True, check=True).stdout
        results[backend] = json.loads(out.strip().splitlines()[-1])
    print("| Backend | Median ms | p95 ms | Peak memory MB | Encoder MB | Macro-F1 | Agrees with PyTorch |")
    print("|---|---|---|---|---|---|---|")
    for b, r in results.items():
        agree = "-"
        if "torch" in results:
            pairs = list(zip(r["predicted"], results["torch"]["predicted"]))
            agree = f"{sum(x == y for x, y in pairs)}/{len(pairs)}"
        size = f"{r['encoder_mb']:.0f}" if r["encoder_mb"] else "-"
        print(f"| {b} | {r['median_ms']:.0f} | {r['p95_ms']:.0f} | {r['peak_memory_mb']:.0f} | {size} "
              f"| {r['macro_f1']:.3f} | {agree} |")
    if args.split == "val" and "torch" in results:
        print("chosen:", choose(results))


if __name__ == "__main__":
    main()
