# Overnight progress 2 (2026-11-23)

Constraints held throughout:
- No training launched, and no checkpoint retrained or modified. The three v3
  checkpoints' hashes are unchanged.
- No frozen split changed and no test-set evaluation; 267 protected files are
  byte-identical.
- The music in the listening package wasn't regenerated.
- LSTM v1 remains the website default.
- Nothing committed, pushed or uploaded.

## 1. Work completed

### Priority 1 — Shareable listening test: ready
- **The file to share:** `dist/MAQAM_AI_listening_test.zip` (31 MB) holds 8 folders
  (`excerpt_01` … `excerpt_08`), each with `prompt.wav` and `A.wav`–`D.wav`. That's 32
  continuations, copied byte-for-byte from the existing package, plus `README.txt` (a
  plain-language listener guide) and `rating_sheet.csv` (32 empty rows, UTF-8 for Excel).
- **Blinding checks** (enforced in code):
  - no answer key, MIDI or JSON in the ZIP;
  - every WAV holds only the audio and format chunks;
  - neutral names and one fixed timestamp for all entries;
  - no system names in any text;
  - the rating sheet matches the answer key exactly;
  - every folder has four different systems and one maqam.
- **Kept private:** `models/v3/v3_main/evaluation/listening_package/PRIVATE_answer_key.json`
  and `models/v3/v3_main/evaluation/share_manifest.json` (ZIP hash and file mapping).
- **Remaining limitation:** a listener could guess the human version from its timing feel,
  because it keeps exact source timing. That's inherent; the guide only says one version
  is the musician's.

### Priority 2 — Bayati investigation: done
See `docs/v3_bayati_investigation.md`. In short:
1. **The tonic-ending metric measured the wrong thing.** "Ends on tonic" was the last note
   of a 32-event window; none of the human Bayati windows ends at a phrase. At true phrase
   endings v3 picks the tonic 41.7% of the time (human 44.4%, v2 44.6%; small n). v2's
   25.2% was partly one lucky seed (16.2% with seeds 42 and 43).
2. **"Favours the 5th" is mid-phrase dwelling:** 16.3% of v3's notes are on the 5th vs
   about 12% for humans, which shows up at arbitrary window cuts. It isn't an ending rule.
3. **Missing modulation colours come from drift, not ignorance.** Teacher-forced, v3
   predicts Bayati's less-common classes almost correctly (7.1% vs 8.1%; Johnny 15.1% vs
   16.5%). In its own continuations they fade from 8.5% to 3.7% across the 32 events,
   while humans go up to 12–16%. This is exposure bias.
4. **Training balance and tonic:** the Johnny group carries most modulation material and
   tonic cadences. Two more Bayati files (0095, 0067) are candidates for expert tonic
   review. A phrase-ending strategy is **not** justified by this evidence.

### Priority 3 — Targeted experiments: prepared, not launched
- **Modulation-aware window sampling** (`modulation_oversample`, default 0, identical
  draws when off): each training window is chosen among 4 random candidates, weighted by
  its share of the maqam's training-fitted less-common classes. Configs
  `v3_modulation_s42` and `v3_modulation_s43` (α = 10) raise the average Bayati window's
  modulation share from 7.6% to 9.7%. This is a deliberate nudge, not a rewrite.
- **Softer augmentation:** `v3_stretch_moderate_s42` and `_s43` (50% of windows,
  0.8–2.5×).
- **Seed replicate:** `v3_main_s43` measures run-to-run variation, which matters given the
  ablation lesson.
- **Colab:** cell 7b in the notebook runs only the names you put in `APPROVED`. The bundle
  was rebuilt (`dist/maqam_v3_colab_bundle.zip`) and the notebook was re-simulated end to
  end.
- **Compatibility:** checkpoints made by the earlier code still resume; the new fields
  are left out of the resume signature at their defaults.

### Priority 4 — Evaluation workflow
- `python -m src.v3.baselines`: v1/v2 continuations with the **same** prompts (2× prompts
  re-encoded as uploads), seeds 42/43 and settings as v3, both timings. Cached; 28 s.
- `python -m src.v3.compare --runs …`: one report with three separate sections:
  **1. Prediction** (pitch bits, teacher-forced calibration), **2. Musical statistics**
  (window-final vs phrase-final tonic, early vs late modulation share, 5th share, pace,
  repetition, register; Bayati and Rast at 1× and 2×) and **3. Human listening** (pending
  until ratings exist).
- `python -m src.v3.bayati_diagnostics`: the full diagnostic suite above (about 2 min).
- `src.v3.evaluate` now saves each continuation's notes; the earlier numbers reproduce
  exactly.
- `listening_analysis` reads the shared sheet's column names ("excerpt", "version").

### Priority 5 — Demo readiness
Rehearsed against the live API: your Bayati file through LSTM v1, v2 and the n-gram; a
type-1 file; a tempo change; very slow and very fast melodies; a Rast phrase labelled
Bayati; a 400-note performance. Requests take 0.1–0.2 s once the model has loaded. Two
clear, low-risk bugs were fixed:
1. **Slow melodies never got pace matching.** With notes of 1 s or more, the pace estimate
   treated every interval as a phrase break, so matching silently did nothing. The website
   now uses note offsets, so only real silences over 1 s count as breaks. The research
   studies' calls are unchanged, so their results are unaffected. When matching can't be
   applied, the user now gets a warning.
2. **A stopped backend showed "Failed to fetch".** It now says the studio service is not
   reachable. Aborted requests stay silent.

No visual or design changes were made.

**Demo tip:** if the studio looks unstyled after editing files, restart `npm run dev`;
the OneDrive file watcher once missed a CSS change.

## 2. Files created or modified

- **Created:**
  - code: `src/v3/share_listening.py`, `src/v3/bayati_diagnostics.py`,
    `src/v3/baselines.py`, `src/v3/compare.py`
  - configs: `configs/taqasim_v3/experiments/{v3_main_s43, v3_modulation_s42,
    v3_modulation_s43, v3_stretch_moderate_s42, v3_stretch_moderate_s43}.json`
  - tests: `tests/test_v3_workflow.py`, `app/frontend/src/api.test.ts`
  - docs: `docs/v3_bayati_investigation.md`, this file
- **Modified:**
  - `src/v3/train.py` (modulation sampling, backward-compatible resume)
  - `src/v3/model.py` (`stop_at_break_after`, off by default)
  - `src/v3/evaluate.py` (saves notes)
  - `src/v3/listening_analysis.py` (shared-sheet columns)
  - `src/rhythm.py`, `src/inference.py` (silence-aware pace for uploads, new warning)
  - `app/frontend/src/api.ts` (clear network errors)
  - `tests/test_v3.py`, `tests/test_rhythm.py`
  - `notebooks/07_colab_training.ipynb` (cell 7b)
- **Generated locally (git-ignored):** `dist/MAQAM_AI_listening_test.zip`, the rebuilt
  `dist/maqam_v3_colab_bundle.zip`, and the `models/v3/{diagnostics, baselines,
  comparison}/` reports. `models/v3/<run>/evaluation/` was refreshed; its listening package
  is untouched.

## 3. Tests and results

| Suite | Result |
|---|---|
| Research `python -m unittest discover -s tests` | 175 passed (1 FastAPI test skipped here) |
| Backend venv: API + v3 serving + v3 evaluate | 29 passed |
| Frontend unit (`npm --prefix app/frontend test`) | 21 passed |
| Frontend build | passed |
| Playwright e2e (live API) | 9 passed |
| Notebook 07 simulated end to end (Drive stubbed) | passed |
| Smoke training with modulation sampling on | passed |

New tests cover:
- the shared ZIP: blindness, byte identity, refusal of metadata chunks and pre-filled
  sheets, and the full share → rate → analyse round trip;
- the diagnostics and comparison helpers;
- the seed-controlled baseline records;
- sampler equivalence when the option is off (draw for draw), oversampling effect,
  training-only rare classes, and config deltas;
- backward-compatible resume;
- silence-aware pace for slow uploads;
- client network-error messages.

## 4. Remaining blockers

- **Listening ratings** are the only evidence of musical quality; they need at least 3
  raters.
- **Expert questions:** tonic of files 0067, 0095 and the three excluded conflicts;
  Bayati half-flat spelling; whether +1/+4 passages are intended Hijaz/Saba modulations.
- **Run-to-run variance is unknown** until `v3_main_s43` is trained.

## 5. Exact next steps for you

1. **Send the listening test:** share `dist/MAQAM_AI_listening_test.zip` (31 MB; use Drive
   or WeTransfer if email refuses it) with Bakarji and at least two more listeners. The
   README inside explains everything. Ask them to return `rating_sheet.csv` with their name
   in the "rater" column. Don't share anything from `models/`.
2. **Analyse the ratings:** save each returned sheet as `ratings/<name>.csv`, then run:
   ```powershell
   python -m src.v3.listening_analysis --key models/v3/v3_main/evaluation/listening_package/PRIVATE_answer_key.json --ratings ratings/a.csv ratings/b.csv ratings/c.csv
   python -m src.v3.compare --runs v3_main v3_no_tempo v3_no_stretch
   ```
   `COMPARE.md` then shows prediction, statistics and listening side by side.
3. **If you approve training** (about 10–20 minutes each on a T4):
   - Upload the rebuilt `dist/maqam_v3_colab_bundle.zip` to `MyDrive/MAQAM_AI_v3/`,
     replacing the old one.
   - In notebook cell 7b, set
     `APPROVED = ['v3_main_s43', 'v3_modulation_s42', 'v3_modulation_s43']` (add the
     stretch pair if you want both experiments). Run cells 1–5, then 7b, then 9.
   - Unzip the export into `models/v3/`. For each new run, run
     `python -m src.v3.evaluate --checkpoint models/v3/<run>/best.pt`, then
     `python -m src.v3.compare --runs v3_main v3_main_s43 v3_modulation_s42 v3_modulation_s43`.
   - **Success criterion for `v3_modulation`,** fixed now: late-continuation (events
     25–32) Bayati modulation share rises above v3_main's 3.7% by more than the
     v3_main vs v3_main_s43 difference, with pitch bits no more than 0.02 worse and pace
     error at 2× still ≤ 0.278.
4. **Website:** don't change the default. Add a v3 model only if listening supports it
   (one config line, see `OVERNIGHT_HANDOVER.md`).
