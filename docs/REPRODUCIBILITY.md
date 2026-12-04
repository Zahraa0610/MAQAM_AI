# Reproducibility

How to rebuild, rerun and check every result. Paths are relative to the repository root. Rubric-by-rubric evidence is in
[RUBRIC_EVIDENCE_MAP.md](RUBRIC_EVIDENCE_MAP.md); the first ten minutes are in [REVIEWER_GUIDE.md](REVIEWER_GUIDE.md).

## 1. Exact commands, settings and tolerances

**Environment:**
- Python 3.10+ (3.12 and 3.13 used), Node 20.19+ or 22.12+. CPU only.
- Peak memory: 266 MB serving all models.
- LSTM v3 was **trained** on a Colab T4 GPU; all evaluation and serving run on CPU.
- Dependencies: `requirements.txt`, `app/backend/requirements.txt`, `app/backend/requirements-dev.txt`,
  `app/frontend/package.json` + `package-lock.json`. Docker: `Dockerfile`, `render.yaml` (hosted deployment; model files are fetched at start-up from a private repository, see `deploy/README.md`).

```bash
python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt scipy -r app/backend/requirements-dev.txt
mkdir -p data/raw/taqasim
.venv/bin/python -c "import urllib.request, src.taqasim as T; urllib.request.urlretrieve(T.ARCHIVE_URL, 'data/raw/taqasim/taqasim_midi.zip')"
.venv/bin/python -m src.taqasim_preprocessing   # rebuilds data/processed; FAILS if the frozen split manifests differ
.venv/bin/python -m src.v3.build                # v3 data (train + validation only)
.venv/bin/python -m src.verify_setup            # compares every artifact with docs/REVIEWER_ARTIFACT_MANIFEST.json
```

| Check | Command | Time | Expected | Tolerance and why |
|---|---|---|---|---|
| n-gram order (public data only) | `python -m src.motion_study select --output /tmp/sel` | ~2 min | pitch N = 4 at 4.6985 bits/event; interval N = 4 at 4.3758; direction N = 3 at 4.6623 | Deterministic counting: exact to 4 decimals |
| **Main comparison** (validation rerun) | `python -m src.final_evaluation --split validation --output models/final_evaluation_v1/reviewer_rerun` | ~10 min CPU | Distance v1 0.162, v2 0.162, pitch × interval 0.349, pitch n-gram 0.478; v1 − n-gram −0.316 [−0.383, −0.234] | Distances ±0.005 (seeded sampling; CPU floating-point differences); teacher-forced bits ±0.0005 |
| v3 vs v1 (validation) | `python -m src.final_selection.study full --specs configs/final_selection/full_validation.json --out rerun`, then `python -m src.final_selection.report models/final_selection_v1/rerun --reference v3_sm42 --stretches 1.0 2.0` | ~25 min CPU | Rhythm difference +0.558 [+0.435, +0.655] | Seeded streams; floating-point differences across machines only |
| Reliability | `python -m src.reliability_check --output <new folder>` | minutes | 54/54 expected = observed | Latency depends on hardware |
| Survey arithmetic | `python docs/user_evidence/verify_survey.py` | seconds | `PASS` | Exact |
| Tests | `python -m unittest discover -s app/backend/tests -t .` · `npm --prefix app/frontend test` · `npm --prefix app/frontend run test:browser` | ~1 min | 37/37 · 37/37 · 12/12 | — |

## 2. Configurations, seeds and frozen settings

**Configurations:**
- Data split and tasks: `configs/taqasim_v1/split_freeze.json`, `configs/taqasim_v1/continuation_tasks.json`.
- V3 data filter and training runs: `configs/taqasim_v3/` (`data_filter.json`, `experiments/` including `v3_stretch_moderate_s42.json`, `finetune/`); training notebook
  `notebooks/07_*` (Colab T4). The selected checkpoint is `v3_stretch_moderate_s42` (seed 42, moderate time-stretch augmentation).
- LSTM v1: `notebooks/06_*`; LSTM v2: `src/lstm_v2_training.py`; n-grams: `notebooks/05_*`, `src/motion_study.py`.
- Final selection rules, fixed before results: `configs/final_selection/`.
- Serving: `app/backend/inference_config.json` (final studio). The previous six-model configuration is kept as
  `app/backend/inference_config.research_all_models.json`.

**Frozen evaluation settings:**
- Seeds 42/43/44; 32-event prompts and 32-event continuations; temperature 1.0; top-p 1.0; register guard ±12 semitones.
- Test: 100 tasks from 20 performances. Validation: 106 tasks.
- Manifest: `configs/final_evaluation/manifest_v1.json`, SHA-256 `a1e45145…`, approved by both team members.

**Do not rerun the test split:** it was evaluated once (git `222fbee`), and the guard refuses a second run without the approved hash.

## 3. Data and checkpoints

| Artifact | In the repository? | Lawful route |
|---|---|---|
| Raw Taqāsīm MIDI | **No** (no explicit licence) | Download it yourself from the author's public repository (command in §1) |
| Processed data (`data/processed/`) | **No** (derived) | Rebuild: `python -m src.taqasim_preprocessing` and `python -m src.v3.build`. The build verifies the frozen split hashes |
| n-gram models | **No** | Rebuild: Notebook 05 (seconds); `python -m src.motion_study select` (~2 min) |
| Vibrato profile | **No** | Rebuild: `python -m src.pitchbend_study` |
| LSTM v1 / v2 / v3 checkpoints | **No** (derived from the data) | Course staff (the instructor or a designated grader) can **request them from the team**: a private ZIP by a non-public link, or read access to the private artifacts repository the hosted studio uses. For grading only; not for redistribution. Check it with `python -m src.team_transfer verify --output <zip>` and `python -m src.verify_setup`. Or retrain: Notebook 06 (v1, ~35 min CPU), `python -m src.lstm_v2_training lstm_v2_long` (~1 h CPU), Notebook 07 (v3, GPU). Retrained LSTMs will differ slightly from the reviewed checkpoints |
| Run outputs (`models/*/REPORT.md`, generated samples) | **No** | Regenerated by the commands above; the numbers are reported in `docs/` |
| Hosted demo | **Yes**, via the link | <https://maqam-ai-d5qf.onrender.com/#/studio>: same code, same checkpoints (fetched privately at startup) |

### How course staff obtain the checkpoints

1. Ask either team member (Aya Al Daouk or Zahraa Jouny) through the course's usual channel.
2. The team sends a private, non-public download link to the checkpoint ZIP, or grants read access to the private artifacts repository.
   No credential or token is ever placed in this repository.
3. Unpack the ZIP into the repository root, then run `python -m src.team_transfer verify --output <zip>` and
   `python -m src.verify_setup`. Every file must match `docs/REVIEWER_ARTIFACT_MANIFEST.json`.

Without the checkpoints, the full workflow can still be checked on the hosted studio, and the n-gram results can be rebuilt from the
public data.

## 4. Verification status (4 December 2026)

**Checks passed:**
- Backend API tests 37/37.
- Frontend unit tests 37/37 and production build.
- Research tests for the motion n-grams and final evaluation: 12 run, 1 skipped.
- `src.verify_setup`: all artifacts present and identical to the manifest.
- `verify_survey.py`: PASS.
- Internal documentation links: 0 broken.
- `src.reliability_check`: 54/54 cases behaved as expected (local CPU, macOS).
- Hosted studio: `/api/health` and `/api/studio/status` returned 200 with v3 inference enabled.

**Not rerun today:**
- Browser tests (12/12 on 2 December).
- The full research suite (1 December: 2 optional AMICOR tests need Notebook 01 data).

**Not yet done (blocker):** an independent rerun by someone outside the team. It needs the checkpoints (§3). The internal rerun
matched exactly (commit `53f5e7e`).
