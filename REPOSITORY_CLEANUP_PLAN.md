# Repository cleanup plan (2026-11-24)

Audit of `main` at `4738046` (working tree clean before cleanup). The rules followed:
- nothing in `models/` or `data/` is deleted, moved or rewritten;
- no checkpoint, frozen manifest, notebook result or private package is deleted;
- application behaviour, inference, training and dataset processing are unchanged;
- tracked documents are moved with `git mv`, so their history is kept;
- nothing is committed or pushed.

"Tracked" means the file is in Git (it is on GitHub). "Ignored" means it exists only on this
computer and `.gitignore` keeps it out of Git.

## 1. How each area was classified

| Class | Paths | Tracked? | Decision |
|---|---|---|---|
| 1. Production code and dependencies | `app/backend/*.py`, `app/backend/requirements*.txt`, `app/backend/inference_config.json`, `app/frontend/src/`, `app/frontend/{index.html,package.json,package-lock.json,vite.config.ts,tsconfig.json,playwright.config.mjs}`, `app/frontend/public/`, `requirements.txt` | Yes | Retain |
| 2. Training, inference and evaluation code | All of `src/` (44 modules), `tests/`, `app/backend/tests/`, `app/frontend/e2e/`, `app/frontend/src/*.test.ts` | Yes | Retain. Every `src/` module is imported by other code or is a command-line entry point that produced a saved result (checked with `git grep` per module). None is obsolete. |
| 3. Configurations and frozen manifests | `configs/maqam_v1/test_freeze.json`, `configs/taqasim_v1/{split_freeze,continuation_tasks}.json`, `configs/taqasim_v3/` | Yes | Retain, untouched |
| 4. Checkpoints and reproducibility artifacts | `models/` (lstm_v1, lstm_v2, ngram_v1, v3 runs, studies, listening packages), `data/raw`, `data/processed`, `dist/*.zip` | Ignored (except `models/microtonal_prototype/`, see §5) | Retain, untouched |
| 5. Historical reports | Root `OVERNIGHT_HANDOVER.md`, `OVERNIGHT_PROGRESS_2.md`, `PHASE4_PROGRESS.md`; `docs/phase2_report.md`, `playback_followup.md`, `maqam_tuning_and_representation.md`, `v3_ablation_report.md`, `v3_bayati_investigation.md`, `MAQAM_AI_PROJECT_STATUS.tex`; the old `README.md` body | Yes | Archive in `docs/archive/` (see §3) |
| 6. Obsolete experiments / unused prototypes | None found. `prototypes/microtonal/` is a working standalone demo that `src/microtonal/build_examples.py` writes data into. | Yes | Retain |
| 7. Generated caches and temporary files | `.pytest_cache/`, all `__pycache__/`, `app/frontend/test-results/`, `app/frontend/dist/`, `app/frontend/tsconfig.tsbuildinfo`, **`app/frontend/.vite/` (tracked by mistake in `9c67491`)** | Only `.vite/` is tracked | Delete the ignored caches; remove `.vite/` from Git tracking (§2) |
| 8. Private files | `models/**/PRIVATE_answer_key.json`, `dist/` (listening ZIPs, model ZIP for the team), `data/` (dataset has no explicit licence), `maqam_preprocessing_review.zip`, future `TRANSFER_MANIFEST_*.json` and returned rating sheets | Ignored | Keep excluded; `.gitignore` tightened (§4) |

## 2. Deletions (generated, regenerated automatically)

| Path | Tracked? | Why it is safe |
|---|---|---|
| `.pytest_cache/` | No | pytest cache |
| `src/__pycache__/`, `src/v3/__pycache__/`, `src/microtonal/__pycache__/`, `tests/__pycache__/`, `app/backend/__pycache__/`, `app/backend/tests/__pycache__/` | No | Python bytecode |
| `app/frontend/test-results/` | No | Playwright screenshots from the last run |
| `app/frontend/tsconfig.tsbuildinfo` | No | TypeScript incremental-build cache |
| `app/frontend/dist/` | No | Production build output; `npm run build` recreates it (done in verification) |
| `app/frontend/.vite/deps/` (14 files, ~26,000 lines) | **Yes** | Vite's dependency pre-bundling cache, committed by accident. **Removed from Git tracking only** (`git rm --cached`); the local copy is left because the running dev server uses it. Vite rebuilds it on any machine. |

Not deleted, although they look temporary: `models/*.log` (training logs inside `models/`, and
`models/` is off-limits) and the two backend/frontend dependency folders (`.venv`, `node_modules`).

## 3. Archive (moved to `docs/archive/`, content unchanged except link paths)

| File | Tracked? | Superseded by | References to update |
|---|---|---|---|
| `README.md` (old body: AMICOR + Notebooks 01–06 + playback diagnostics) | Yes | New `README.md` + master report. Saved as `docs/archive/README_notebooks_01-06.md` because it holds the per-notebook results. | — |
| `OVERNIGHT_HANDOVER.md` | Yes | Master report §C, §G | `app/README.md` |
| `OVERNIGHT_PROGRESS_2.md` | Yes | Master report §C, §D | `docs/v3_bayati_investigation.md` (moves with it) |
| `PHASE4_PROGRESS.md` | Yes | Master report §C, §F. Still the record of the **pre-registered round-2 checks**. | `src/v3/round2_checks.py` (docstring and report text), `notebooks/07_colab_training.ipynb` (one Markdown cell), `TEAM_HANDOFF.md` |
| `docs/phase2_report.md` | Yes | Master report §C–§E | `app/backend/inference_config.json` (`note` text only), `TEAM_HANDOFF.md` |
| `docs/playback_followup.md` | Yes | Master report §E | — |
| `docs/maqam_tuning_and_representation.md` | Yes | Master report §B, §E; microtonal study | `docs/MICROTONAL_SOLUTION_STUDY.md` |
| `docs/v3_ablation_report.md` | Yes | Master report §C | `TEAM_HANDOFF.md` |
| `docs/v3_bayati_investigation.md` | Yes | Master report §E | notebook 07 Markdown, `TEAM_HANDOFF.md` |
| `docs/MAQAM_AI_PROJECT_STATUS.tex` | Yes | Master report (whole). Figures stay in `docs/figures/`, which `src/v3/report_figures.py` writes to; the archived `.tex` gets `\graphicspath{{../figures/}}`. | `src/v3/report_figures.py` docstring |

`docs/archive/README.md` explains what each archived file is and what replaced it.

**Kept in `docs/` (current reference documents):**
- `MAQAM_AI_MASTER_REPORT.md` (new, authoritative);
- `v3_experiment.md`: the pre-registered v3 evaluation and listening rules, cited by `src/v3/listening_analysis.py` and `round2_checks.py`;
- `MICROTONAL_SOLUTION_STUDY.md` and `MICROTONAL_INTEGRATION_REPORT.md`: current tuning design and tests;
- `figures/`: generated figures (tracked, small).

## 4. `.gitignore` additions

- `.pytest_cache/`, `app/frontend/.vite/`: caches.
- `TRANSFER_MANIFEST_*.json`: written by `src.team_transfer` at the root.
- `ratings*/` and `*_ratings*.csv`: returned listening sheets (rater identities).
- `.claude/`: local assistant settings.

## 5. Approval items (approved and carried out on 2026-11-24, except the last row)

| Item | Tracked? | Recommendation | Risk |
|---|---|---|---|
| `models/microtonal_prototype/` (91 files, ~80 MB, mostly WAV) | Was tracked (commit `4738046`); **now untracked and ignored**, local copy kept | Done. Untrack it and add it to `.gitignore`, like the rest of `models/`. Keep the small JSON summaries or move them to `docs/`. Rebuilding needs private checkpoints plus the CC0 guitar bank, so first share it with the team as a ZIP. | Untracking does not shrink GitHub history (it stays in `4738046`); only a history rewrite would, which is not recommended now. |
| `dist/MAQAM_AI_code_snapshot.zip` | No | **Deleted.** Recreate if ever needed with `python -m src.team_transfer code`. Reason: it predates the GitHub push and `TEAM_HANDOFF.md` already says not to use it. | None: ignored, and the code is on GitHub |
| `maqam_preprocessing_review.zip` (root, Oct 27) | No | **Moved to `dist/`** (SHA-256 unchanged). Reason: move into `dist/` so the root holds only project files | None |
| `docs/v3_experiment.md` status header says "not trained" | Yes | Leave the pre-registered text as written; the master report gives the current status | — |

## 6. Risks and recovery

- **Every tracked change is staged, not committed.** `git restore --staged --worktree <path>` or
  `git checkout -- .` after `git reset` undoes it; archived files are `git mv` renames.
- **Deleted caches** are all regenerated by the tools that made them (pytest, Python, Vite,
  TypeScript, Playwright).
- **`app/frontend/.vite/`** stays on disk; it only leaves Git.
- **Notebook 07** changes only two path strings in one Markdown cell; outputs and code are
  untouched, and `tests/test_v3_round2.py` re-checks the notebook.
