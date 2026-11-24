# Overnight handover — taqasim_v3 ready for Colab GPU training (2026-11-22)

**In one line:** the v3 experiment is implemented, tested and packaged for Colab. **Nothing
was trained.** No historical artifact changed, the website and its default model (LSTM v1)
are untouched, and nothing was committed, pushed or uploaded.

## What I implemented

| File | What it is |
|---|---|
| `src/v3/representation.py` | v3 events: `P:<pitch>` + `D:<bin><legato/detached>`, 3 rest and 3 phrase-break length bins, causal local-tempo buckets, time-stretching, decoding |
| `src/v3/model.py` | Maqam + tempo-conditioned 2-layer LSTM (988k parameters); grammar-safe sampling with tempo **lock** (follow the user's pace) or **dynamic** |
| `src/v3/train.py` | GPU training (mixed precision on CUDA, CPU fallback), balanced sampling, augmentation, exact validation, atomic checkpoints every 100 steps, exact resume, CPU-safe `best.pt` |
| `src/v3/build.py` | Builds `data/processed/taqasim_v3` from the frozen v1 export; verifies hashes and split identities; writes train + validation only; fits statistics on training only |
| `src/v3/package_colab.py` | Writes `dist/maqam_v3_colab_bundle.zip` (code + configs + data, hashed) |
| `src/v3/serve.py` | Serves a trained v3 checkpoint through the website's inference service (`kind: "lstm_v3"`); not enabled in the config |
| `src/v3/listening_analysis.py` | Applies the pre-registered listening rules to the rating sheets: means, paired Wilcoxon, rank-biserial effect size, decision |
| `src/v3/evaluate.py` | Local comparison with v1/v2: comparable pitch bits/note, generation statistics at 1× and 2× slower prompts, pace following, blind listening package |
| `configs/taqasim_v3/` | `data_filter.json` (excludes 3 tonic-conflict Bayati training files), a keep-conflicts variant, and 4 experiment configs (`v3_main`, `v3_no_tempo`, `v3_no_stretch`, `v3_smoke`) |
| `notebooks/07_colab_training.ipynb` | Colab notebook: GPU check → Drive mount → unzip + hash check → data checks → GPU smoke test → resumable training → ablations → curves → CPU export zip |
| `tests/test_v3.py`, `tests/test_v3_serving.py`, `tests/test_listening_analysis.py` | 18 + 6 + 5 tests (listed below) |
| `src/inference.py`, `src/rhythm.py`, `app/backend/service.py` | v3 branch, a representation-independent pace-matching scaler (gives identical v1 results), and v3 vocabulary checks in the status endpoint |
| `docs/v3_experiment.md` | Audit evidence, design rationale, and the pre-registered evaluation and listening plan with decision rules |
| `.gitignore` | Added `models/v3/` and `dist/` (local runs and the upload bundle) |

`data/processed/taqasim_v3/` and `dist/maqam_v3_colab_bundle.zip` were generated locally.
Both are git-ignored and contain no test data.

## Why these changes (the Bayati audit, in short)

Full numbers are in `docs/v3_experiment.md`.

- **Tonic:** all three tonic-conflict files are Bayati training files (two fit a C tonic),
  and 15 of the 16 fourth/fifth-ambiguous files are Bayati. v3 excludes the three
  conflicts, reversibly, pending expert confirmation.
- **Modulations:** human Bayati continuations use the Hijaz/Saba colours (+1, +4) about
  twice as often as the LSTM (13.5% vs 6.2% of notes). The Johnny group, where this
  happens, is the minority, so v3 balances sampling across maqam × group cells.
- **Pace:** the current models ignore the prompt's pace (r ≈ 0.0 vs human 0.52). v3 adds
  tempo conditioning and 0.7–3.0× time-stretch augmentation.
- **Long notes and articulation:** v1 capped durations at 0.94 s and lost articulation.
  v3 has 16 duration bins up to 3.27 s, a legato/detached flag, and rest and break lengths.
- **New baseline for pitch:** v1 needs 1.94 bits per note to predict pitch (Bayati 2.04,
  Rast 1.80); v2 needs 1.87 (Bayati 1.97).

## Tests and checks run tonight

| Check | Result |
|---|---|
| `python -m unittest discover -s tests` | **156 passed** (127 existing + 29 new: 18 v3, 6 v3 serving, 5 listening analysis); 1 FastAPI test skipped here and passing in the backend venv |
| Backend venv: `app.backend.tests.test_api` + `tests.test_v3_serving` | 17 + 6 passed (includes a v3 entry served through the API) |
| `npm --prefix app/frontend test` / `run build` | 18 passed / built |
| Playwright e2e (live API) | 9 passed |
| v3 smoke training on CPU, including resume and refusing a mismatched config | passed (seconds) |
| Bundle unzipped into an empty folder and trained from there (no other project code) | passed, hashes verified, bit-identical result |
| Notebook 07 executed locally with Google Drive stubbed (smoke config; ablation cell skipped) | all other cells ran |
| `src.v3.evaluate` on the smoke checkpoint, including listening rendering | ran end to end; v1/v2 rows reproduce the earlier rhythm study exactly |
| 267 protected files (v1 data/configs, v1 checkpoint, n-gram, Notebooks 01–06, earlier diagnostics) | byte-identical |

The 17 v3 tests cover: vocabulary, the training-only fit, grammar, articulation, long-note
bins, causal tempo with phrase reset, stretching, decoding, model shapes, state carry,
generation grammar/register/determinism, balanced sampling, package integrity and
tampering, absence of test performances, v1 task alignment, and training → checkpoint →
**exact resume after a simulated disconnect** → CPU export, plus resuming a GPU (mixed-precision) checkpoint on a CPU runtime.

The smoke model is untrained, so its numbers mean nothing; its outputs were deleted. No
v3 quality results exist yet.

## What remains

1. **Train on Colab:** `v3_main`, then the two ablations. Expect roughly 10–20 minutes
   each on a T4 (estimate).
2. **Evaluate locally and run the blind listening test.** The decision rules are in
   `docs/v3_experiment.md` §3.
3. **Website v3 adapter: now implemented, but deliberately not enabled.** `src/v3/serve.py`
   plus a `kind: "lstm_v3"` branch in `src/inference.py` and in the backend status check
   serve a v3 checkpoint through the same upload → generate → pace-match → export path as
   v1 (tempo lock, the preset's temperature, top-p and register guard). The checkpoint
   must match `data/processed/taqasim_v3/v3_vocabulary.json`. Tested with a tiny untrained
   checkpoint (plumbing only, not quality). To offer v3 in the studio **after** listening
   results support it, add this entry to `models` in `app/backend/inference_config.json`,
   keep `"default_model": "lstm"`, and restart the API:
   ```json
   {"id": "lstm_v3", "label": "LSTM v3 (experimental)", "kind": "lstm_v3", "path": "models/v3/v3_main/best.pt"}
   ```
4. **Expert questions:** the three tonic-conflict files, half-flat spelling (Bayati +1 vs
   +2), and whether +1/+4 are Hijaz/Saba excursions.
5. **Final test set:** run it once, only after model and decoding settings are frozen.

## Exactly what to do tomorrow

1. **Refresh the bundle** (seconds; safe to repeat). From the repository root:
   ```powershell
   python -m src.v3.build
   python -m src.v3.package_colab
   ```
   Expected output: `dist\maqam_v3_colab_bundle.zip`, about 0.9 MB, 136 training and 20
   validation performances, `test_performances_included: 0`.
2. **Upload exactly one file to Google Drive:** `dist\maqam_v3_colab_bundle.zip` →
   `MyDrive/MAQAM_AI_v3/maqam_v3_colab_bundle.zip`. Don't upload the raw MIDI ZIP,
   `data/processed/taqasim_v1`, checkpoints or any credentials; the bundle already has
   everything training needs.
3. **Open the notebook:** in https://colab.research.google.com use *File → Upload
   notebook* → `notebooks/07_colab_training.ipynb`. Then *Runtime → Change runtime type →
   T4 GPU*.
4. **Run cells 1–5** (GPU check, Drive mount and authorization, unpack and verify, data
   check, smoke test). Stop if any assertion fails.
5. **Run cell 6** with `EXPERIMENT = 'v3_main'`. If Colab disconnects, reconnect, re-run
   cells 1–4 and cell 6 again: it resumes from `MyDrive/MAQAM_AI_v3/runs/v3_main/last.pt`.
6. **Optionally run cell 7** (the `v3_no_tempo` and `v3_no_stretch` ablations), then
   cell 8 (curves) and cell 9 (export).
7. **Download** `MyDrive/MAQAM_AI_v3/export/maqam_v3_runs.zip` and unzip it into
   `models/v3/`, so you have `models/v3/v3_main/best.pt`.
8. **Evaluate locally** (CPU, a few minutes):
   ```powershell
   python -m src.v3.evaluate --checkpoint models/v3/v3_main/best.pt --listening
   ```
   Read `models/v3/v3_main/evaluation/COMPARISON.md`. Send
   `models/v3/v3_main/evaluation/listening_package/` to raters **after deleting
   `PRIVATE_answer_key.json`** from the copy you send.
9. **Analyse the ratings with the pre-registered rules.** Collect the filled-in
   `rating_sheet.csv` copies (one per rater, at least 3 raters), then run:
   ```powershell
   python -m src.v3.listening_analysis --key models/v3/v3_main/evaluation/listening_package/PRIVATE_answer_key.json --ratings ratings/rater1.csv ratings/rater2.csv ratings/rater3.csv
   ```
   `analysis/LISTENING_RESULTS.md` gives per-system means (overall, Bayati, Rast), the
   paired Wilcoxon test and effect size for v3 vs v1, and a SELECTABLE / NOT selectable
   decision. Until then, don't change the website default or claim v3 sounds better.

**Housekeeping:** the backend server I started earlier may still be running on port 8000;
stop it with Ctrl+C or close the terminal if you don't need it.
