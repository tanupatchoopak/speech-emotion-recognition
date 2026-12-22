"""Serving code for the speech emotion model. Importing it makes the project's `src/` modules importable."""
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CANDIDATES = [os.environ.get("SRC_DIR"), _ROOT / "src", _ROOT.parent / "01_speech_emotion" / "src"]
SRC_DIR = next((Path(p) for p in _CANDIDATES if p and (Path(p) / "predictors.py").exists()), None)
if SRC_DIR is None:
    raise ImportError("cannot find the model code (predictors.py); set SRC_DIR to 01_speech_emotion/src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
