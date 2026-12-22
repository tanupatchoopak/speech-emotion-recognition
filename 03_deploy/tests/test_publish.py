import json
import os
import subprocess
import sys

import pytest

from scripts.publish import DEPLOY, build_model_bundle, build_space_bundle, check_replacement


def test_space_bundle(tmp_path):
    names = build_space_bundle(tmp_path, "someone/model", "abc123")
    assert {"app.py", "README.md", "requirements.txt", "service/recognizer.py", "src/predictors.py"} <= names
    assert not any(n.endswith((".pt", ".wav", ".csv", ".ipynb", ".pyc")) for n in names)
    assert json.loads((tmp_path / "model_ref.json").read_text()) == {"repo": "someone/model", "revision": "abc123"}


def test_space_bundle_starts_on_its_own(tmp_path, tiny_dir):
    """Nothing the Space imports may be missing from the bundle."""
    build_space_bundle(tmp_path, "someone/model", "abc123")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "SRC_DIR")} | {"MODEL_DIR": str(tiny_dir)}
    subprocess.run([sys.executable, "-c", "import app; app.build_demo(); assert app.recognizer"],
                   cwd=tmp_path, env=env, check=True)


def test_model_bundle(tiny_dir, tmp_path):
    names = build_model_bundle(tiny_dir, tmp_path)
    assert names == {"config.json", "results/final_model.json", "results/wav2vec2-base_improved_head.pt", "README.md"}
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\nlicense: cc-by-nc-sa-4.0\n") and "10.1371/journal.pone.0196391" in readme


def test_space_bundle_ignores_stray_files(tmp_path):
    stray = DEPLOY / "space" / "stray-test-file.env"
    stray.write_text("SECRET=1")
    try:
        assert not any("stray" in n for n in build_space_bundle(tmp_path, "someone/model", "abc123"))
    finally:
        stray.unlink()


def test_existing_files_are_not_deleted_silently():
    ours, remote = {"README.md", "app.py"}, [".gitattributes", "README.md", "thesis.pdf"]
    with pytest.raises(SystemExit, match="thesis.pdf"):
        check_replacement(ours, remote, replace=False)
    check_replacement(ours, remote, replace=True)
    check_replacement(ours, [".gitattributes", "README.md"], replace=False)
