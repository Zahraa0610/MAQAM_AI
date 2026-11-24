# MAQAM AI

**An Arabic maqam co-composer.** Upload the start of a melody as MIDI, choose Rast or Bayati,
and a trained model proposes continuations that you can hear, compare and download as MIDI or
WAV. Everything runs locally: a React studio in the browser and a FastAPI backend with CPU
PyTorch.

Zahraa Jouny and Aya Al Daouk, EECE 490, American University of Beirut.

**→ Full status, architecture, results, limitations and plan:
[docs/MAQAM_AI_MASTER_REPORT.md](docs/MAQAM_AI_MASTER_REPORT.md)**

## What it does today

- **Input:** one monophonic MIDI melody; Rast or Bayati on any tonic (the models learned Rast
  on C and Bayati on D).
- **Models:**
  - LSTM v1 (default);
  - LSTM v2;
  - two LSTM v3 checkpoints (experimental);
  - an n-gram baseline.

  All are trained on the Rast and Bayati performances of the
  [Taqāsīm MIDI dataset](https://github.com/FadiGhawanmeh/TaqasimDataset).
- **Output:** 1–4 continuations of 16–64 events, shown on a piano roll and played with a
  simple browser synth. Downloads contain your melody plus the continuation.
- **Tonic suggestion:**
  - the studio suggests the likely tonic from the melody's notes;
  - it warns when your choice conflicts, or when a fourth/fifth ambiguity remains;
  - it is a statistical hint, not a reliable detector.
- **Pace matching** (on by default) makes the continuation follow your melody's tempo.
- **Maqam tuning** (experimental, off by default):
  - lowers the half-flat degrees with provisional offsets, in playback, WAV and pitch-bend
    MIDI;
  - the offsets have not been reviewed by an Arabic-music expert.

**Not yet:**
- no listener ratings;
- no oud sound;
- characteristic Bayati notes fade in long continuations;
- the frozen test set has not been evaluated.

See the master report, §E and §F.

## Quick start (Windows PowerShell, from the repository root)

```powershell
python -m venv app/backend/.venv
.\app\backend\.venv\Scripts\python.exe -m pip install -r app/backend/requirements-dev.txt
npm --prefix app/frontend ci
.\app\backend\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --reload   # terminal 1
npm --prefix app/frontend run dev                                                                              # terminal 2
```

Open <http://127.0.0.1:5173/#/studio>.

**Generation needs the trained models.** They are private and not on GitHub:
- unzip the team model ZIP in the repository root;
- rebuild the processed data first.

Both steps are in [TEAM_HANDOFF.md](TEAM_HANDOFF.md).

## Repository layout

| Path | Contents |
|---|---|
| `app/` | The website: `frontend/` (React, TypeScript, Vite) and `backend/` (FastAPI). See [app/README.md](app/README.md). |
| `src/` | Data processing, models, generation, inference, rhythm, microtonal tuning, evaluation (`src/v3/` for the v3 models) |
| `configs/` | Frozen split and task manifests (`taqasim_v1/`, `maqam_v1/`) and v3 experiment configs |
| `notebooks/` | 01–02 AMICOR (original dataset), 03–04 Taqāsīm exploration and preprocessing, 05 n-gram, 06 LSTM v1, 07 v3 training on Colab |
| `tests/` | Research test suite |
| `prototypes/microtonal/` | Standalone page comparing 12-tone and maqam tuning |
| `docs/` | [Master report](docs/MAQAM_AI_MASTER_REPORT.md), [v3 pre-registered evaluation rules](docs/v3_experiment.md), [microtonal study](docs/MICROTONAL_SOLUTION_STUDY.md) and [integration report](docs/MICROTONAL_INTEGRATION_REPORT.md), and [earlier reports](docs/archive/README.md) |
| `models/`, `data/`, `dist/` | Private and git-ignored: checkpoints, datasets, shareable ZIPs |

## Tests

```powershell
python -m unittest discover -s tests                                                 # research (in the research venv)
.\app\backend\.venv\Scripts\python.exe -B -m unittest discover -s app/backend/tests  # API
npm --prefix app/frontend test; npm --prefix app/frontend run build                  # frontend
npm --prefix app/frontend run test:browser                                           # browser, with both servers running
```

## Data and attribution

- **Taqāsīm MIDI dataset:** F. Al-Ghawanmeh, A. R. Jensenius and K. Smaïli,
  [*How can machine translation help generate Arab melodic improvisation?*](https://aclanthology.org/2023.eamt-1.38/),
  EAMT 2023. The repository requests citation and gives no explicit licence; academic-use
  permission is being confirmed, so the data and the derived checkpoints are not redistributed.
- **AMICOR** ([repository](https://github.com/FadiGhawanmeh/AMICOR)): the original dataset of
  Notebooks 01–02, kept for reproducibility.
- **Fonts:** SIL OFL 1.1, notices in `app/frontend/public/font-licenses/`.
- **Guitar samples** used for offline listening files: FreePats, CC0.
