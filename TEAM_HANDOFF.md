# Team handoff: setting up MAQAM AI on Aya's laptop (2026-11-23)

This gets you the same code, data, trained models and website that Zahraa has. It takes about
30–45 minutes, mostly installs. Everything runs on CPU; no GPU is needed.

You get the **code from GitHub** (`main`, which includes all the v3 and round-2 code since commit
`7098528` on 2026-11-23) and the **trained models from one private ZIP** that Zahraa sends you:

| ZIP | What it holds |
|---|---|
| `MAQAM_AI_models_for_Aya.zip` (~46 MB) | Trained checkpoints and their metadata: LSTM v1 and v2, the n-gram baseline, and all eight v3 runs, plus the frozen vocabularies and validation results. It also has the full resumable training state (optimizer and RNG) for LSTM v1, LSTM v2 and the paused `lstm_v2_h256` ablation. |

`MAQAM_AI_code_snapshot.zip` was a stopgap from before the push. You don't need it; use `git clone`.

**v3 resume state:** the v3 `last.pt` files were never downloaded from Colab. They are in Zahraa's
Google Drive at `MyDrive/MAQAM_AI_v3/runs/<run>/last.pt`. In practice you won't need them. All
eight v3 runs **finished by early stopping**, so resuming one exits immediately. Changing any
training setting (more epochs, a different patience) makes `last.pt` refuse to load with "made
with a different config", so a changed setting is always a new experiment: a new config name
and a new output folder. The `best.pt` files in the ZIP are enough for evaluation, listening
tests and the website.

What is deliberately **not** included:
- the raw Taqāsīm dataset (you download it from its source in step 3);
- processed training data (you rebuild it in step 3, and the build verifies the frozen splits);
- the private listening answer keys and the expert listening packages;
- audio renders and any secrets.

Keep the ZIP private, and don't post them or upload them anywhere public. The dataset has no
explicit licence yet (academic-use permission is still to be confirmed), and the checkpoints are
derived from it.

## 1. Install the tools

- Python 3.10 or newer (3.13 is what Zahraa uses), Git, and Node 20.19+ or 22.12+ with npm.
- VS Code with the Python and Jupyter extensions (optional, for the notebooks).

## 2. Get the code

**Use a short folder path**, such as `C:\MAQAM_AI`. The AMICOR dataset has very long file
names, and deep folders hit Windows' 260-character path limit. Avoid OneDrive or Desktop
subfolders several levels deep.

```powershell
cd C:\
git clone https://github.com/Zahraa0610/MAQAM_AI.git
cd MAQAM_AI
git log -1 --oneline   # should be 7098528 or newer
```

Later, to pick up Zahraa's changes: `git switch main` then `git pull`.

All commands below run from this folder: the **repository root**, the one that contains `src/`,
`app/`, `configs/` and `tests/`.

Research environment (training scripts, evaluation, notebooks):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt scipy
```

On macOS/Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe` throughout.
SciPy is only needed for the listening analysis.

## 3. Rebuild the data (this also checks the frozen splits)

1. Download the Taqāsīm MIDI archive into `data/raw/taqasim/taqasim_midi.zip`. Either run the
   first cells of `notebooks/03_taqasim_exploration.ipynb`, or:

   ```powershell
   New-Item -ItemType Directory -Force data/raw/taqasim
   .\.venv\Scripts\python.exe -c "import urllib.request, src.taqasim as T; urllib.request.urlretrieve(T.ARCHIVE_URL, 'data/raw/taqasim/taqasim_midi.zip')"
   ```

   The archive is about 2.9 MB from github.com/FadiGhawanmeh/TaqasimDataset, pinned to commit
   `95877b9`. Its SHA-256 must be `1fbe826a5e3c01407b997645e7901adae4c753e444a922815fa9f50598d989c6`;
   the preprocessing refuses any other file.
2. Rebuild the processed data. **Do not use `--init-freeze`**: the frozen split and test manifests
   are already in `configs/` and must not be recreated.

   ```powershell
   .\.venv\Scripts\python.exe -m src.taqasim_preprocessing
   .\.venv\Scripts\python.exe -m src.v3.build
   ```

   The first command fails if anything differs from the frozen manifests in `configs/taqasim_v1/`.
   The second writes only training and validation data; test performances are never exported
   to v3.
3. **Optional, the original AMICOR experiment** (Notebooks 01–02). It's only needed for two
   preprocessing tests and for the early AMICOR results. Install 7-Zip with RAR support, run
   `notebooks/01_data_exploration.ipynb` (it downloads AMICOR into `data/raw/`), then:

   ```powershell
   .\.venv\Scripts\python.exe -m src.preprocessing
   ```

## 4. Add the trained models

Copy `MAQAM_AI_models_for_Aya.zip` into the repository root, then:

1. **Check it first.** The second number should be `none`: it means the vocabulary files you
   rebuilt in step 3 are byte-identical to the ones the checkpoints were trained with.

   ```powershell
   .\.venv\Scripts\python.exe -m src.team_transfer verify --output MAQAM_AI_models_for_Aya.zip
   ```

   If it lists files under `data/processed/`, stop and tell Zahraa: your data build differs, and the
   models would refuse to load.
2. **Unzip it in the repository root.** Paths inside the ZIP already include `models/...` and
   `data/processed/...`. `-Force` is needed because the three vocabulary and manifest files
   already exist from step 3. It is safe only because step 1 showed they are identical.

   ```powershell
   Expand-Archive MAQAM_AI_models_for_Aya.zip -DestinationPath . -Force
   ```

`TRANSFER_MANIFEST_models.json` lists every file with its SHA-256 hash. It's an untracked file at
the repository root; delete it or leave it, but don't commit it.

## 5. Check that everything works

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Expect 185 tests with 1 skipped (the FastAPI test, which runs in the website environment
instead). If you skipped the AMICOR step, the two `test_preprocessing` tests fail with "Raw data
not found"; that's expected.

This whole setup (steps 2–6) was rehearsed on 2026-11-23 in an empty folder, using only the code,
the model ZIP and the raw archives. The rebuilt data matched the checkpoints byte for byte, all 185 tests
passed (1 skipped), and the website generated with all three models.

## 6. Run the website

```powershell
python -m venv app/backend/.venv
.\app\backend\.venv\Scripts\python.exe -m pip install -r app/backend/requirements-dev.txt
npm --prefix app/frontend ci
```

Terminal 1:

```powershell
.\app\backend\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2:

```powershell
npm --prefix app/frontend run dev
```

Open http://127.0.0.1:5173/#/studio, upload a monophonic MIDI file, choose Rast or Bayati and
generate. The default model is **LSTM v1**. LSTM v2 and the n-gram can be chosen in the model menu.
The v3 models are research checkpoints and are not on the website yet.

Website tests: `.\app\backend\.venv\Scripts\python.exe -m unittest discover -s app/backend/tests`.

## 7. Keep your work separate and merge it safely

Never work directly on `main`. Use one branch per task:

```powershell
git switch main
git pull
git switch -c aya/drift-diagnosis
# ... work, then commit small steps on your branch:
git add src/v3/drift.py tests/test_v3_drift.py docs/drift_report.md
git commit -m "Add drift diagnosis by continuation position"
git push -u origin aya/drift-diagnosis
```

Then open a pull request on GitHub into `main` and ask Zahraa to review it before merging.

Before opening the pull request, update your branch with `git switch main`, `git pull`,
`git switch aya/drift-diagnosis`, `git merge main`, then re-run the tests.

- **Add files by name.** Don't use `git add .`: it can pick up `TRANSFER_MANIFEST_models.json`,
  `app/frontend/.vite/` or other local files. `models/`, `data/` and `dist/` are ignored, but check
  `git status` before every commit.
- **Write new experiments under new names.** Use a new config in `configs/taqasim_v3/experiments/`
  and a new folder under `models/v3/`, so the two of you never edit the same results.
- **Share results as numbers in a report** (e.g. `docs/...md`) plus, if needed, a small ZIP of the
  new run folder. Use the same ZIP structure as the transfer (`python -m src.team_transfer` shows
  the pattern). Never commit checkpoints.
- **Conflicts are most likely** in `PHASE4_PROGRESS.md`, `README.md` and
  `app/backend/inference_config.json`. Agree who edits which one.

## 8. Resuming or continuing training

| Situation | What to do |
|---|---|
| A Colab v3 run was interrupted | Re-run Notebook 07 Steps 1–4, then Step 6. The notebook finds `MyDrive/MAQAM_AI_v3/runs/<run>/last.pt` and continues exactly, and finished runs are skipped. Locally, re-running the same `python -m src.v3.train --data data/processed/taqasim_v3 --config <config> --out <same folder>` command does the same. |
| You want to continue a finished v3 run | You can't, by design: it early-stopped, and changing settings breaks the resume signature. Make a new config (copy one in `configs/taqasim_v3/experiments/`, change `name` and the setting) and train it into a new folder. |
| You need a new v3 experiment on Colab | Add the config, rebuild the bundle with `python -m src.v3.package_colab`, upload `dist/maqam_v3_colab_bundle.zip` to your own `MyDrive/MAQAM_AI_v3/`, and add the run name to Notebook 07 Step 6. That step checks each config changes only its intended setting, so extend its `EXPECTED_CHANGES` list. Bring results back with `python -m src.v3.import_runs`. |
| The paused `lstm_v2_h256` ablation (2 epochs done) | `python -m src.lstm_v2_training lstm_v2_h256` resumes from `models/lstm_v2/lstm_v2_h256/training_state.pt` (in the ZIP). |
| LSTM v1 | Finished. Notebook 06 can resume with `MAQAM_LSTM_RESUME=1`, but there's no reason to retrain it. |

## 9. Where things are

| What | Where |
|---|---|
| Project overview and per-notebook results | `README.md`, `docs/phase2_report.md` |
| v3 design and pre-registered decision rules | `docs/v3_experiment.md` |
| Round-1 v3 results and the Bayati investigation | `docs/v3_ablation_report.md`, `docs/v3_bayati_investigation.md` |
| Round-2 status, checks and commands | `PHASE4_PROGRESS.md` |
| Colab training notebook | `notebooks/07_colab_training.ipynb` |
| Model comparison tables | `models/v3/comparison_round2/COMPARE.md` (round 2), `models/v3/comparison/COMPARE.md` (round 1) |

| Full project status report (LaTeX) | `docs/MAQAM_AI_PROJECT_STATUS.tex`, figures in `docs/figures/` |

## 10. Where the research stands (2026-11-23)

- **Website default:** LSTM v1. LSTM v2 and the n-gram are selectable.
- **v3** (8 checkpoints in the ZIP): every v3 run predicts real validation music better than v1
  (pitch bits/note about 1.77 vs 1.94).
- **Round 2:** `v3_stretch_moderate` passed its pre-registered checks; `v3_modulation` failed
  (worse prediction, and modulation notes still fade). The details are in `PHASE4_PROGRESS.md`,
  section 2.
- **Most promising on paper:** `v3_stretch_moderate_s42`. Nothing is decided until the blind
  round-2 listening ratings are in (`dist/MAQAM_AI_listening_test_round2.zip`, which goes to
  listeners only).
- **Not started:** the drift diagnosis (why Bayati's characteristic notes fade during free
  generation), and the final summary and submission checklist. The deadline is 2026-11-30.

## 11. Rules we're keeping until the final evaluation

- **Never touch the test set.** No script should read test data until the model and generation
  settings are frozen. `configs/taqasim_v1/` holds the frozen membership; never regenerate it.
- **Never overwrite a checkpoint** under `models/`. New experiments get new names.
  `src.v3.import_runs` refuses to overwrite.
- **Commit and push only on your own branch; merge into `main` only through a reviewed pull
  request** (section 7). `models/`, `data/` and `dist/` are git-ignored on purpose; never force-add
  them.
- **Keep the listening test blind.** Only the `dist/MAQAM_AI_listening_test*.zip` files go to
  listeners. The answer keys (`PRIVATE_answer_key.json`, under `models/`) stay with Zahraa until
  the ratings are in.
- **The website default stays LSTM v1** until the listening ratings support a change and we both
  agree.
