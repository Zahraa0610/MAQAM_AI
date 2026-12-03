# MAQAM AI

**An Arabic maqam co-composer.** A musician who has started a melody in maqam Rast or Bayati and is stuck uploads it as MIDI; MAQAM AI
proposes 1–4 continuations to hear, compare, edit and download as MIDI or WAV. It suggests; it does not replace the musician.
Everything runs locally: a React studio in the browser and a FastAPI backend with CPU PyTorch.

Zahraa Jouny and Aya Al Daouk — EECE 490, American University of Beirut.

**Reviewers start here → [docs/REVIEWER_GUIDE.md](docs/REVIEWER_GUIDE.md)** (one representative task, expected result, baseline,
a difficult case, the strongest findings and how to verify them). Evidence for each of the 13 rubric criteria:
[docs/EVIDENCE_INDEX.md](docs/EVIDENCE_INDEX.md); self-assessment: [docs/GRADING_RUBRIC_AUDIT.md](docs/GRADING_RUBRIC_AUDIT.md);
final model decision: [docs/FINAL_MODEL_SELECTION_STUDY.md](docs/FINAL_MODEL_SELECTION_STUDY.md).

## What it does

- **Input:** one monophonic MIDI melody (≥ 8 notes, ≤ 5 MB); Rast or Bayati on any tonic (models learned Rast on C, Bayati on D).
- **Models in the studio (final, 2026-12-02):** **MAQAM AI — LSTM** (LSTM v3 `v3_stretch_moderate_s42`, default) and
  **N-gram — Statistical baseline** (pitch × interval). LSTM v1 (internal fallback), LSTM v2, `v3_main` and the pitch n-gram
  are kept and served by id but hidden; see [docs/FINAL_MODEL_SELECTION_STUDY.md](docs/FINAL_MODEL_SELECTION_STUDY.md)
  (v3 was not part of the frozen test benchmark). Trained on the Rast and Bayati performances of the
  [Taqāsīm MIDI dataset](https://github.com/FadiGhawanmeh/TaqasimDataset) (139 train / 20 validation / 20 test performances).
- **Output:** 16–64 events per continuation, piano roll, browser synth playback (not an oud), MIDI and WAV export.
- **Helpers:** tonic suggestion with conflict warnings; pace matching (off by default for the LSTM, which follows tempo itself; on for the n-gram); every lossy conversion step is listed.
- **Experimental, off by default:** maqam tuning (provisional half-flat offsets) and expressive vibrato (rates measured in the
  training recordings); independent toggles with an A/B comparison. Neither has been reviewed by an Arabic-music expert.

## Key results (validation, confirmed once on the frozen test set)

| Finding | Evidence |
|---|---|
| LSTM v1 continuations are much closer to human continuations than the n-gram baseline — validation −0.316 [−0.383, −0.234]; **test (run once) −0.260 [−0.340, −0.161]** | [FINAL_EVALUATION.md](docs/FINAL_EVALUATION.md) |
| N = 4 (3 events of context) re-derived with the one-SE rule; direction-only n-grams predict pitch worse, interval n-grams better; a pitch × interval product beats LSTM v1 on pitch prediction but not in free generation | [DIRECTION_NGRAM_STUDY.md](docs/DIRECTION_NGRAM_STUDY.md) |
| Scarce data: the pitch × interval n-gram trained on 25% of the data matches the original n-gram trained on 100% (2.12 ± 0.04 vs 2.14 pitch bits/note) and beats it from 50% on | [DATA_EFFICIENCY_STUDY.md](docs/DATA_EFFICIENCY_STUDY.md) |
| Source pitch bends are vibrato/glide ornaments in 23 of 159 files, not microtones; data-derived vibrato layer | [EXPRESSIVE_PITCH_BEND_STUDY.md](docs/EXPRESSIVE_PITCH_BEND_STUDY.md) |
| Temperature 1.0–1.1 keeps note-to-note jumps within human variation | [figures/temperature_study/REPORT.md](docs/figures/temperature_study/REPORT.md) |
| No split leakage; models copy less than human continuations do; a wrong maqam label is not detectable (residual risk) | [RESPONSIBLE_ML.md](docs/RESPONSIBLE_ML.md) |
| **Final product model (validation only, not in the frozen test):** LSTM v3 follows the user's tempo and its rhythm statistics are much closer to human continuations than v1's (+0.558 [+0.435, +0.655] for v1); the v1/v3 difference is mostly rhythm and articulation; combining models gave no gain | [FINAL_MODEL_SELECTION_STUDY.md](docs/FINAL_MODEL_SELECTION_STUDY.md) |
| 54/54 end-to-end API cases (re-run 2026-12-02 with the v3 default) and 12/12 browser tests behave as expected; ≤ 0.72 s per request on CPU (64 events × 4 continuations) | [RELIABILITY_TEST_REPORT.md](docs/RELIABILITY_TEST_REPORT.md) |

Prof. Joseph Bakarji (instructor, AI and music) reviewed and confirmed the output and noted that a bigger dataset would allow improvements
([EXPERT_FEEDBACK.md](docs/EXPERT_FEEDBACK.md)). In a preliminary musician survey (2026-12-03), two musicians (an oud player and a qanun player) rated one Rast and one Bayati prompt with three anonymous samples each: both said the continuations were **usable with minor editing (2/2)**; mean maqam authenticity 4.92/5, coherence 4.17, continuity 4.17, rhythm 4.00 (12 ratings each). Samples are not yet mapped to models, so these are not v3-specific scores ([MUSICIAN_EVALUATION_RESULTS.md](docs/user_evidence/MUSICIAN_EVALUATION_RESULTS.md)). With n = 2 this is
descriptive evidence only; the other quality statements above are symbolic proxies.

## Setup (≈ 10 minutes plus downloads)

Requirements: Python 3.10+ (3.12/3.13 used), Node 20.19+ or 22.12+, Git; CPU only.

```bash
git clone https://github.com/Zahraa0610/MAQAM_AI.git && cd MAQAM_AI
python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt scipy -r app/backend/requirements-dev.txt
# 1) public raw data (no explicit licence: download it yourself, do not redistribute)
mkdir -p data/raw/taqasim
.venv/bin/python -c "import urllib.request, src.taqasim as T; urllib.request.urlretrieve(T.ARCHIVE_URL, 'data/raw/taqasim/taqasim_midi.zip')"
.venv/bin/python -m src.taqasim_preprocessing      # rebuilds data/processed and verifies the frozen split manifests
.venv/bin/python -m src.v3.build                   # v3 data (train + validation only)
# 2) trained checkpoints: private team ZIP (see docs/REVIEWER_GUIDE.md §Access), then
.venv/bin/python -m src.motion_study select        # rebuilds the direction/interval n-grams (~2 min)
.venv/bin/python -m src.pitchbend_study            # rebuilds the vibrato profile
.venv/bin/python -m src.verify_setup               # checks every artifact against docs/REVIEWER_ARTIFACT_MANIFEST.json
```
Windows: use `.venv\Scripts\python.exe` and `New-Item -ItemType Directory -Force data/raw/taqasim`.

**Run the studio** (two terminals, from the repository root):
```bash
.venv/bin/python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
npm --prefix app/frontend ci && npm --prefix app/frontend run dev
```
Open <http://127.0.0.1:5173/#/studio>. API docs: <http://127.0.0.1:8000/docs>.
Fallback to the previous configuration (LSTM v1 default, all models visible): start the backend with
`MAQAM_INFERENCE_CONFIG=inference_config.research_all_models.json` (PowerShell: `$env:MAQAM_INFERENCE_CONFIG='inference_config.research_all_models.json'`).

**Tests**
```bash
.venv/bin/python -m unittest discover -s tests                 # research (2 AMICOR tests need optional Notebook 01 data)
.venv/bin/python -B -m unittest discover -s app/backend/tests  # API with real checkpoints
npm --prefix app/frontend test && npm --prefix app/frontend run build
npm --prefix app/frontend run test:browser                     # both servers running, Chrome installed
.venv/bin/python -m src.reliability_check                      # 54 end-to-end cases + latency
```

**Troubleshooting:** studio shows old behaviour → another server holds port 8000; "Generation unavailable" → run
`python -m src.verify_setup` to see which artifact is missing; Windows path errors → clone to a short path such as `C:\MAQAM_AI`.

## Repository layout

| Path | Contents |
|---|---|
| `app/` | Website: `frontend/` (React, TypeScript, Vite) and `backend/` (FastAPI). [app/README.md](app/README.md) |
| `src/` | Data processing, models, generation, inference, studies (`motion_*`, `data_efficiency`, `pitchbend_study`, `expression`, audits, `final_evaluation`); `src/v3/` for v3 |
| `configs/` | Frozen split/task manifests (`taqasim_v1/`), v3 configs, `final_evaluation/manifest_v1.json` |
| `notebooks/` | 01–02 AMICOR, 03–04 Taqāsīm preprocessing, 05 n-gram, 06 LSTM v1, 07–08 v3 on Colab |
| `tests/` | Research tests |
| `docs/` | [Master report](docs/MAQAM_AI_MASTER_REPORT.md), studies, audits, [status](docs/FINAL_PROJECT_STATUS.md), [presentation guide](docs/PRESENTATION_GUIDE.md), [archive](docs/archive/README.md) |
| `models/`, `data/`, `dist/` | Private and git-ignored: checkpoints, datasets, shareable ZIPs |

## Data and attribution

- **Taqāsīm MIDI dataset:** F. Al-Ghawanmeh, A. R. Jensenius and K. Smaïli,
  [*How can machine translation help generate Arab melodic improvisation?*](https://aclanthology.org/2023.eamt-1.38/), EAMT 2023.
  **Use in this project was recommended by the dataset author**, Dr. Fadi Al-Ghawanmeh (email to Zahraa Jouny, 28 October 2026),
  who advised using it instead of AMICOR for generation. The repository requests citation and has no explicit licence, and the
  email does not cover redistribution, so the MIDI files and derived checkpoints are not published (see [RESPONSIBLE_ML.md](docs/RESPONSIBLE_ML.md)).
- **AMICOR** ([repository](https://github.com/FadiGhawanmeh/AMICOR)): the original dataset of Notebooks 01–02, kept for reproducibility.
- **Fonts:** SIL OFL 1.1, notices in `app/frontend/public/font-licenses/`. **Guitar samples** for offline listening files: FreePats, CC0.
