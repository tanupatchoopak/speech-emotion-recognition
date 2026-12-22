"""Publish the model or the demo to Hugging Face. Add --dry-run to only list the files.

Files in the target repo that are not part of the bundle are deleted, but only with --replace.

    python scripts/publish.py model --model-dir DIR --repo USER/NAME
    python scripts/publish.py space --repo USER/NAME --model-repo USER/NAME --model-revision COMMIT

Needs a write token in HF_TOKEN (or a saved `hf auth login`).
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[1]
PROJECT = DEPLOY.parent / "01_speech_emotion"
MODEL_FILES = ["config.json", "results/final_model.json", "results/wav2vec2-base_improved_head.pt"]
SPACE_FILES = ["app.py", "README.md", "requirements.txt", "packages.txt"]      # named, so stray files stay out
SPACE_SERVICE_FILES = ["__init__.py", "audio.py", "backends.py", "recognizer.py", "text.py"]
MODEL_README_HEAD = """---
license: cc-by-nc-sa-4.0
base_model: facebook/wav2vec2-base
language: en
pipeline_tag: audio-classification
---

"""
MODEL_README_TAIL = """
## Licence and citation
CC BY-NC-SA 4.0, because the head was trained on RAVDESS: non-commercial use, attribution, same licence.

Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).
PLoS ONE 13(5): e0196391. https://doi.org/10.1371/journal.pone.0196391
"""


def listing(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.is_file()}


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def build_model_bundle(model_dir: Path, out: Path) -> set[str]:
    for name in MODEL_FILES:
        copy(Path(model_dir) / name, out / name)
    card = (PROJECT / "MODEL_CARD.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(MODEL_README_HEAD + card + MODEL_README_TAIL, encoding="utf-8")
    return listing(out)


def build_space_bundle(out: Path, model_repo: str, model_revision: str) -> set[str]:
    for name in SPACE_FILES:
        copy(DEPLOY / "space" / name, out / name)
    for name in SPACE_SERVICE_FILES:
        copy(DEPLOY / "service" / name, out / "service" / name)
    for source in (PROJECT / "src").glob("*.py"):
        if source.name != "app.py":
            copy(source, out / "src" / source.name)
    (out / "model_ref.json").write_text(json.dumps({"repo": model_repo, "revision": model_revision}))
    return listing(out)


def check_replacement(ours: set[str], remote: list[str], replace: bool) -> None:
    """Stop before deleting files that someone else put in the target repo."""
    lost = sorted(set(remote) - ours - {".gitattributes"})
    if lost and not replace:
        raise SystemExit("the target repo has other files, which would be deleted: " + ", ".join(lost)
                         + "\nCheck --repo, then add --replace to go ahead.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["model", "space"])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model-repo")
    parser.add_argument("--model-revision")
    parser.add_argument("--replace", action="store_true", help="allow deleting other files in the target repo")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.what == "model" and not args.model_dir:
        parser.error("model needs --model-dir")
    if args.what == "space" and not (args.model_repo and args.model_revision):
        parser.error("space needs --model-repo and --model-revision")

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        names = (build_model_bundle(args.model_dir, out) if args.what == "model"
                 else build_space_bundle(out, args.model_repo, args.model_revision))
        print(f"{args.what} -> {args.repo}")
        for name in sorted(names):
            print(f"  {name} ({(out / name).stat().st_size:,} bytes)")
        if args.dry_run:
            return
        from huggingface_hub import HfApi
        api = HfApi()
        if args.what == "model":
            api.create_repo(args.repo, exist_ok=True)
        else:
            api.create_repo(args.repo, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", exist_ok=True)
        check_replacement(names, api.list_repo_files(args.repo, repo_type=args.what), args.replace)
        commit = api.upload_folder(repo_id=args.repo, repo_type=args.what, folder_path=out, delete_patterns="*",
                                   commit_message="Publish from GitHub")
        print("commit:", commit.oid)


if __name__ == "__main__":
    main()
