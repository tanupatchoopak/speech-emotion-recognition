# GOTCHAS

_Repeatable, non-obvious traps only. Each: symptom / cause / avoidance / verification._

## Notebook and `src/` copies drift apart
- Symptom: a fix in `src/*.py` has no effect in Colab, or a rerun overwrites the Drive copy with old code.
- Cause: each module is written to Drive by a `%%writefile` cell in a notebook (data → 03, models + train → 05,
  pretrained → 06, augment → 07, predictors → 08, app → 10).
- Avoid: edit both together (or regenerate the notebook from `src/`), then rerun that notebook's writefile cell.
- Verify: the cell body equals the file in `src/` (diff, ignoring a trailing newline).

## Colab gives no GPU
- Symptom: "Cannot connect to GPU backend" although T4 is selected; CNN training (step 5) takes >12 min per epoch on CPU.
- Cause: the free-tier GPU usage limit.
- Avoid: run CPU-friendly steps (4, 6 from cached features, 8–10) on CPU; leave step 5 for a GPU session.
  wav2vec2-base feature extraction on CPU runs about 1.1 s per clip (THAI SER: 5,395 clips took about 1 h 40 min);
  the THAI SER feature cache is saved every 500 clips, so a rerun resumes instead of starting over.
- Verify: `torch.cuda.is_available()` and the runtime label in the top right.

## Drive mount times out
- Symptom: `ValueError: mount failed` after about 2 minutes.
- Cause: the "Connect to Google Drive" permission dialog was not approved in time; it needs the account owner's click.
- Avoid: rerun the mount cell and approve the dialog straight away.
- Verify: the cell prints `Mounted at /content/drive`.

## Microphone blocked in an embedded browser
- Symptom: the Gradio demo shows "no microphone found".
- Cause: the browser hosting the notebook blocks microphone access (seen in an embedded app browser).
- Avoid: open the notebook in a normal browser and allow the microphone, or use the upload button.
- Verify: the recorder shows a waveform while speaking.

## CPU vs GPU retraining moves scores
- Symptom: a rerun with the same code and cached features gives different validation/test numbers.
- Cause: floating-point differences between hardware accumulate over training; test has only 120 clips.
- Avoid: compare against the seed spread, not a single run; do not read gaps of 0.01–0.04 as real.
- Verify: plain wav2vec2 head, seed 0: test 0.771 (GPU) vs 0.724 (CPU), seed spread 0.71–0.78.

## Blank `cause` read as NaN
- Symptom: a Pandas4Warning from `.fillna("")` on `error_analysis.csv`.
- Cause: pandas turns empty strings into NaN by default.
- Avoid: `pd.read_csv(path, keep_default_na=False)` (used in steps 9 and 10).
- Verify: no warning in the step 9 / 10 output.

## Colab kernel state is gone after a disconnect
- Symptom: variables from an earlier cell (`meta`, `feats`, `cv`) are undefined; the notebook shows "Connect" again.
- Cause: an idle or closed Colab tab ends the runtime; only Drive files survive.
- Avoid: analyse saved outputs on Drive (`thai_ser_actor_split_predictions.csv`, `split.csv`, the feature cache)
  instead of relying on kernel variables; mounting Drive in the new runtime needs the user's click.
- Verify: `print(len(meta))` in a new cell before reusing state.
