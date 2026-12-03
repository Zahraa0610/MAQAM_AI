# Team handoff: set up MAQAM AI and continue development

This file holds only the steps to get a working copy and the rules for working on it. For
status, results, the private-file list and training commands, see
[docs/MAQAM_AI_MASTER_REPORT.md](docs/MAQAM_AI_MASTER_REPORT.md) (§F unfinished work, §G
reproduction).

**Setup:**
- **Time:** about 30–45 minutes, mostly installs.
- **Hardware:** CPU only.
- **Tools:**
  - Python 3.10+ (3.13 is used);
  - Git;
  - Node 20.19+ or 22.12+;
  - for the optional AMICOR notebooks, 7-Zip with RAR support.

## 1. Code

Use a **short path**: AMICOR file names exceed Windows' 260-character limit in deep folders
(OneDrive/Desktop).

```powershell
git clone https://github.com/Zahraa0610/MAQAM_AI.git C:\MAQAM_AI
cd C:\MAQAM_AI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt scipy
```

Run all commands from this repository root. On macOS/Linux use `.venv/bin/python`.

## 2. Data (also verifies the frozen splits)

```powershell
New-Item -ItemType Directory -Force data/raw/taqasim
.\.venv\Scripts\python.exe -c "import urllib.request, src.taqasim as T; urllib.request.urlretrieve(T.ARCHIVE_URL, 'data/raw/taqasim/taqasim_midi.zip')"
.\.venv\Scripts\python.exe -m src.taqasim_preprocessing
.\.venv\Scripts\python.exe -m src.v3.build
```

- **The two build commands check what they write.**
  - The first fails if anything differs from `configs/taqasim_v1/`.
  - The second writes training and validation data only.
- **Never pass `--init-freeze`.**

## 3. Trained models (private ZIP from Zahraa)

Copy `MAQAM_AI_models_for_Aya.zip` into the repository root, then:

```powershell
.\.venv\Scripts\python.exe -m src.team_transfer verify --output MAQAM_AI_models_for_Aya.zip
Expand-Archive MAQAM_AI_models_for_Aya.zip -DestinationPath . -Force
```

- **Check first:** the verify step's second number must be `none`. This means your rebuilt
  vocabularies match the checkpoints. If it lists files, stop and compare builds.
- **Don't commit the ZIP or its manifest:** both the ZIP and `TRANSFER_MANIFEST_models.json`
  are git-ignored.

## 4. Check, then run the website

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests     # 1 skip expected; 2 AMICOR tests fail without Notebook 01 data
python -m venv app/backend/.venv
.\app\backend\.venv\Scripts\python.exe -m pip install -r app/backend/requirements-dev.txt
npm --prefix app/frontend ci
.\app\backend\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --reload   # terminal 1
npm --prefix app/frontend run dev                                                                              # terminal 2
```

- **Open** <http://127.0.0.1:5173/#/studio> and generate with each model in the menu.
- **If the studio seems to run old code,** another backend is still on port 8000. Stop it and
  start again.

## 5. Working on the code

- **Branches:**
  - one branch per task: `git switch main; git pull; git switch -c <name>/<task>`;
  - merge into `main` only through a reviewed pull request;
  - before opening the PR, merge `main` into your branch and re-run the tests.
- **Committing:**
  - add files by name, never `git add .`;
  - check `git status` before every commit.
- **New experiments:**
  - use a new config in `configs/taqasim_v3/experiments/` and a new folder under `models/v3/`;
  - share results as a short report plus, if needed, a ZIP in the `src.team_transfer` layout.
- **Training and evaluation commands:** master report §G.5.

## 5b. New on `aya/final-submission` (2026-12-01)

- After unzipping the models, rebuild the two small new artifacts (not in the older team ZIP):
  `python -m src.motion_study select` (pitch × interval n-gram, ~2 min) and `python -m src.pitchbend_study` (vibrato profile).
- `python -m src.verify_setup` lists anything still missing.
- One virtual environment is enough: `pip install -r requirements.txt scipy -r app/backend/requirements-dev.txt` in `.venv`.
- What changed and what is still open: [docs/FINAL_PROJECT_STATUS.md](docs/FINAL_PROJECT_STATUS.md).
- **Final test run:** add your name to `approved_by` in `configs/final_evaluation/manifest_v1.json` only after reading it
  ([docs/FINAL_EVALUATION.md](docs/FINAL_EVALUATION.md)); the script refuses to run the test split with fewer than two names.

## 6. Rules until the final evaluation

- **Never read the test set** until the model and decoding settings are frozen (master report
  §H). Never regenerate `configs/taqasim_v1/`.
- **Never overwrite a checkpoint.** `src.v3.import_runs` refuses to.
- **Never commit `models/`, `data/` or `dist/`.** The author approved our use of the dataset, but it
  has no explicit licence and redistribution was not discussed; the checkpoints are derived from it.
- **Keep listening tests blind.** Only `dist/MAQAM_AI_listening_test*.zip` goes to listeners;
  answer keys stay private.
- **Defaults (final, 2026-12-02):** MAQAM AI — LSTM (v3 `v3_stretch_moderate_s42`) is the default, the pitch × interval n-gram
  is the visible baseline, LSTM v1 is the hidden fallback, and maqam tuning and vibrato are off by default
  ([docs/FINAL_MODEL_SELECTION_STUDY.md](docs/FINAL_MODEL_SELECTION_STUDY.md)).
