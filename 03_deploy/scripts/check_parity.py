"""Does the service agree with the step 8 evaluation? Uses the same 30 test clips as the step 10 notebook.

    python scripts/check_parity.py --model-dir DIR --ravdess DIR

DIR/results/predictions.csv comes from step 8. RAVDESS (208 MB) is downloaded into --ravdess if it is not there.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.recognizer import Recognizer  # noqa: E402
from data import ensure_ravdess  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--model-dir", type=Path, required=True)
parser.add_argument("--ravdess", type=Path, required=True)
args = parser.parse_args()

files = {p.name: p for p in ensure_ravdess(args.ravdess, args.ravdess / "audio")}
final = json.loads((args.model_dir / "results" / "final_model.json").read_text())["model"]
rows = pd.read_csv(args.model_dir / "results" / "predictions.csv")
rows = rows[(rows["split"] == "test") & (rows["model"] == final)].sample(30, random_state=0)
recognizer = Recognizer(args.model_dir)
agree = 0
for _, row in rows.iterrows():
    name = row["path"].replace("\\", "/").rsplit("/", 1)[-1]
    p = recognizer.predict_file(files[name])
    agree += p.emotion == row["pred"]
    if p.emotion != row["pred"]:
        print(f"{name}: step 8 {row['pred']}, service {p.emotion} ({p.confidence:.2f})")
print(f"{agree}/30 agree")
sys.exit(agree != 30)
