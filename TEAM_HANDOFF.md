# Team handoff: setting up MAQAM AI on Aya's laptop (2026-11-23)

This gets you the same code, data, trained models and website that Zahraa has. It takes about
30–45 minutes, mostly installs. Everything runs on CPU; no GPU is needed.

You will receive two private ZIPs from Zahraa (not via GitHub):

| ZIP | What it holds |
|---|---|
| `MAQAM_AI_code_snapshot.zip` | The full working code: every file Git tracks, plus the new v3 code that isn't committed yet. Only needed until Zahraa pushes; after that, `git clone` replaces it. |
| `MAQAM_AI_models_for_Aya.zip` | Trained checkpoints and their metadata: LSTM v1 and v2, the n-gram baseline, and all eight v3 runs, plus the frozen vocabularies and validation results. It also has the full resumable training state (optimizer and RNG) for LSTM v1 and v2. |

**v3 resume state:** the v3 `last.pt` files were never downloaded from Colab. They are in Zahraa's
Google Drive at `MyDrive/MAQAM_AI_v3/runs/<run>/last.pt` (round 2 is in the same folder). You only
need them to continue training an existing v3 run, and if so Zahraa can share that Drive folder
with you. The `best.pt` files in the ZIP are enough for evaluation, listening tests and the website.

What is deliberately **not** included:
- the raw Taqāsīm dataset (you download it from its source in step 3);
- processed training data (you rebuild it in step 3, and the build verifies the frozen splits);
- the private listening answer keys and the expert listening packages;
- audio renders and any secrets.

Keep both ZIPs private, and don't post them or upload them anywhere public. The dataset has no
explicit licence yet (academic-use permission is still to be confirmed), and the checkpoints are
derived from it.

## 1. Install the tools

- Python 3.10 or newer (3.13 is what Zahraa uses), Git, and Node 20.19+ or 22.12+ with npm.
- VS Code with the Python and Jupyter extensions (optional, for the notebooks).

## 2. Get the code

**Use a short folder path**, such as `C:\MAQAM_AI`. The AMICOR dataset has very long file
names, and deep folders hit Windows' 260-character path limit. Avoid OneDrive or Desktop
subfolders several levels deep.

**Until Zahraa pushes**, unzip `MAQAM_AI_code_snapshot.zip` into a new folder called `MAQAM_AI`.
Then, from inside that folder:

```powershell
git init   # optional: lets you diff against the pushed version later
```

**After Zahraa pushes**, use the repository instead:

```powershell
git clone https://github.com/Zahraa0610/MAQAM_AI.git
cd MAQAM_AI
```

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

`TRANSFER_MANIFEST_models.json` (and `TRANSFER_MANIFEST_code.json` from the code snapshot) list
every file with its SHA-256 hash.

## 5. Check that everything works

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Expect 185 tests with 1 skipped (the FastAPI test, which runs in the website environment
instead). If you skipped the AMICOR step, the two `test_preprocessing` tests fail with "Raw data
not found"; that's expected.

This whole setup (steps 2–6) was rehearsed on 2026-11-23 in an empty folder, using only the two
ZIPs and the raw archives. The rebuilt data matched the checkpoints byte for byte, all 185 tests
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

## 7. Where things are

| What | Where |
|---|---|
| Project overview and per-notebook results | `README.md`, `docs/phase2_report.md` |
| v3 design and pre-registered decision rules | `docs/v3_experiment.md` |
| Round-1 v3 results and the Bayati investigation | `docs/v3_ablation_report.md`, `docs/v3_bayati_investigation.md` |
| Round-2 status, checks and commands | `PHASE4_PROGRESS.md` |
| Colab training notebook | `notebooks/07_colab_training.ipynb` |
| Model comparison tables | `models/v3/comparison_round2/COMPARE.md` (round 2), `models/v3/comparison/COMPARE.md` (round 1) |

## 8. Where the research stands (2026-11-23)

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

## 9. Rules we're keeping until the final evaluation

- **Never touch the test set.** No script should read test data until the model and generation
  settings are frozen. `configs/taqasim_v1/` holds the frozen membership; never regenerate it.
- **Never overwrite a checkpoint** under `models/`. New experiments get new names.
  `src.v3.import_runs` refuses to overwrite.
- **Don't commit, push or merge** without agreeing first. `models/`, `data/` and `dist/` are
  git-ignored on purpose.
- **Keep the listening test blind.** Only the `dist/MAQAM_AI_listening_test*.zip` files go to
  listeners. The answer keys (`PRIVATE_answer_key.json`, under `models/`) stay with Zahraa until
  the ratings are in.
- **The website default stays LSTM v1** until the listening ratings support a change and we both
  agree.
