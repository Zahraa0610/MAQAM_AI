# Phase 4 progress (2026-11-23): round 2 trained, evaluated and packaged for listening

Scope of this session: the round-2 training request took priority, so this file covers getting
`v3_modulation` (2 seeds), `v3_stretch_moderate` (2 seeds) and `v3_main_s43` ready to run,
plus the tools to judge their melodic quality. The Phase 4 drift diagnosis (Priority 1) and the
scheduled-sampling experiment are **not started** (see section 6).

Constraints held:
- no full training on CPU;
- no checkpoint changed (`v3_main`, `v3_no_tempo` and `v3_no_stretch` hashes verified);
- no split changed, and the test set was not read;
- the round-1 listening ZIP is byte-identical;
- the website default is still LSTM v1;
- nothing was committed or pushed.

## 1. Completed implementation

- **Notebook 07 rewritten for round 2** (`notebooks/07_colab_training.ipynb`). Steps 1–8 run
  top to bottom:
  - **Step 5 smoke test:** on the GPU it runs mixed-precision training, saves checkpoints,
    simulates a disconnect partway through a run and resumes, runs the modulation and moderate
    sampler paths, and loads the result on CPU.
  - **Step 6 training cell:** a selector with all five runs switched on. Before anything trains,
    it checks that each config's name matches, that it changes only its intended setting
    relative to `v3_main`, and that it uses the same architecture.
  - **Protection:** Step 6 refuses the round-1 names and refuses to start on CPU unless you allow
    it. If you re-run it after a disconnect, finished runs are skipped and the interrupted one
    resumes.
  - **Step 7** shows a status table and learning curves.
  - **Step 8** exports only the round-2 runs, with an `EXPORT_MANIFEST.json` of SHA-256 hashes.
  - **Round 1** sits in a disabled appendix.
- **`src/v3/import_runs.py` (new): safe local import.**
  - It never overwrites an existing run folder and always refuses the round-1 names.
  - It checks every file's hash and refuses unexpected paths.
  - It requires each config to match the local config byte for byte.
  - It loads each `best.pt` on CPU with the vocabulary fingerprint and checks `test_set_used = false`.
  - Files are staged in a temporary folder and moved into place only after every check passes.
- **`src/v3/round2_listening.py` (new): blind round-2 listening package.**
  - Versions: the musician's version, LSTM v1 (the website default), and up to three v3 runs.
  - Same 8 validation excerpts and settings as round 1. Its v1, v3_main and musician audio
    reproduce round 1 byte for byte (24/24 checked).
  - All v3 runs use the same random stream per excerpt, so differences come from the weights,
    not from the luck of the draw.
  - Criteria are the five you asked for: maqam character, melodic continuity, rhythmic
    coherence, creativity/usefulness, and overall preference (the primary outcome).
- **Updated tools:**
  - `src/v3/share_listening.py` handles 4 or 5 versions and criteria defined in the answer key,
    and adds a `listener_background` column (expert / musician / listener). Its blinding filter
    now matches whole words, so "overall_preference" no longer trips on "reference". The round-1
    ZIP still rebuilds to the same hash (75cc7463…).
  - `src/v3/listening_analysis.py` reads the criteria and primary outcome from the answer key
    and reports results by background, so the Arabic-music expert can be read separately.
  - `src/v3/compare.py` gains a `--listening` option and a criteria-agnostic listening table.
- **Configs:** the five round-2 configs are marked "APPROVED for round 2"; only the `status`
  text changed.
- **Bundle:** `dist/maqam_v3_colab_bundle.zip` was rebuilt (sha256 ffed1ee0…, 0.91 MB,
  20 files plus the manifest, no test data).

## 2. Round-2 results (validation only, 2026-11-23)

All five runs trained on a Colab Tesla T4 and passed `src.v3.import_runs` (hashes, configs,
vocabulary fingerprint, `test_set_used = false`). Nothing existing was overwritten; all 10
pre-existing checkpoints have unchanged hashes. Full tables are in
`models/v3/comparison_round2/COMPARE.md`, and the checks are in `ROUND2_CHECKS.md` in the same folder.

| Run | bits/event | pitch bits/note | Bayati pitch bits | Bayati modulation share (late, events 25–32) | pace error 2× | pace corr. 2× |
|---|---:|---:|---:|---:|---:|---:|
| v3_main | 4.7586 | 1.7709 | 1.8424 | 5.8% (3.7%) | 0.261 | 0.31 |
| v3_main_s43 | 4.7607 | 1.7687 | 1.8586 | 5.7% (4.0%) | 0.262 | 0.34 |
| v3_modulation_s42 | 4.8070 | 1.8091 | 1.9037 | 6.4% (3.7%) | 0.246 | 0.41 |
| v3_modulation_s43 | 4.8245 | 1.7977 | 1.8987 | 6.3% (5.1%) | 0.271 | 0.31 |
| v3_stretch_moderate_s42 | 4.7636 | 1.7660 | 1.8586 | 7.5% (7.5%) | 0.254 | 0.37 |
| v3_stretch_moderate_s43 | 4.7856 | 1.7738 | 1.8776 | 6.6% (4.7%) | 0.250 | 0.32 |
| human | – | – | – | 13.8% (14.0%) | 0 | 0.52 |
| LSTM v1 (website default, paced) | – | 1.942 | 2.041 | 5.9% (5.0%) | 0.278 | 0.27 |

Pre-registered objective checks:
- **`v3_stretch_moderate`: PASS** (both seeds pass all four checks).
- **`v3_modulation`: FAIL.** Both seeds lose 0.027–0.038 pitch bits/note (limit 0.02), mostly in
  Bayati (+0.06). Only s43 raises late Bayati modulation beyond the noise floor.

What this means:
1. **The second seed of `v3_main` is almost identical on prediction** (1.769 vs 1.771 pitch
   bits/note), so the v3 training is stable. Its generation statistics vary much more. Late Bayati
   modulation at 2× is 8.5% vs 3.3% across the two seeds. The pre-registered noise floor, taken
   from one pair at 1× (0.3 points), therefore **understates** the real sampling noise. Treat
   differences of a few points in the generation statistics as unproven.
2. **Modulation-aware sampling did not work as intended.** Oversampling windows with
   less-common notes made the model worse at predicting real Bayati music and did not consistently
   keep those notes alive late in a continuation. This rules out the simplest data-side fix; the
   fading looks like an exposure-bias / decoding problem, which is Priority 1's diagnosis.
3. **Moderate stretch costs nothing measurable and keeps tempo following.** Prediction is equal
   to `v3_main` within noise, pace error and pace correlation at 2× are as good or better, and
   seed s42 has the highest late Bayati modulation share of any model (7.5%; no fade from events
   1–32). Seed s43 is at 4.7%, so the effect is not shown to be reliable.
4. **Every v3 run still predicts real music much better than LSTM v1 and v2** (about 0.17 bits/note
   below v1). Every model still uses Bayati's less-common notes at under half the human rate.

**Most promising on paper: `v3_stretch_moderate_s42`.** That is a screening result, not a
quality claim. No winner is declared until the blind listening ratings are in.

Listening selection (pre-registered: the lower validation bits/event per family):
`v3_modulation_s42` and `v3_stretch_moderate_s42`. The blind round-2 package is built:
- **Private, stays with Zahraa:** `models/v3/listening_round2/package/`, which includes `PRIVATE_answer_key.json`.
- **Share with listeners:** `dist/MAQAM_AI_listening_test_round2.zip`. It has 50 entries, about 38 MB, sha256 `3454d1e3…`, and no answer key.

The drift diagnosis (Priority 1) has not started; earlier evidence is in `docs/v3_bayati_investigation.md`.

## 3. Experiments prepared
Each changes one thing relative to `v3_main`; Step 6 checks this before training.

| Run | Change | Question |
|---|---|---|
| `v3_main_s43` | seed 43 | How much do two identical runs differ? This is the noise floor for every comparison below. |
| `v3_modulation_s42`, `_s43` | modulation-aware window sampling (α 10, rare-class threshold 2.5%) | Do Bayati modulation colours fade less during free generation? |
| `v3_stretch_moderate_s42`, `_s43` | stretch on 50% of windows over 0.8–2.5× (was 70% over 0.7–3.0×) | Does lighter augmentation keep tempo following and lose less melodic character? |

### Pre-registered checks (written before any round-2 result exists)
- **Noise floor:** for each statistic, *gap* = |v3_main − v3_main_s43|.
- **`v3_modulation` passes the objective check if both seeds meet all three:**
  - late Bayati modulation share (events 25–32) is above v3_main's 3.7% by more than the gap;
  - validation pitch bits per note are no more than 0.02 worse than v3_main;
  - pace error at 2× is at most 0.278.
- **`v3_stretch_moderate` passes the objective check if both seeds meet all three:**
  - pace error at 2× is at most 0.278, and pace-following correlation at 2× is no more than 0.05
    below v3_main;
  - pitch bits are no more than 0.02 worse;
  - late Bayati modulation share is no lower than v3_main's minus the gap.
- **Listening selection** (validation-only, no test data): from each family, take the seed with
  the lower validation bits per event. The round-2 test is then the musician's version, LSTM v1,
  v3_main, best `v3_modulation` and best `v3_stretch_moderate`. Both families go to listening even
  if a check fails, because the checks are proxies; their results are reported next to the ratings.
- **Listening decision** (`listening_analysis`):
  - at least 3 raters, including the Arabic-music expert;
  - **improvement claim:** the candidate's overall preference is at least v3_main's, overall
    and for Bayati, with no criterion more than 0.5 below;
  - **website default:** the same rule against LSTM v1, plus your explicit approval.

## 4. Training commands and Colab instructions
1. **Upload** `dist/maqam_v3_colab_bundle.zip` to Google Drive at `MyDrive/MAQAM_AI_v3/`, replacing
   the old bundle.
   - That's the only file to upload.
   - Leave `MyDrive/MAQAM_AI_v3/runs/` (round 1) as it is.
2. **Open the notebook:** upload `notebooks/07_colab_training.ipynb` to Colab and choose
   *Runtime → Change runtime type → T4 GPU*.
3. **Run Steps 1 → 8 in order.** Step 6 trains the five runs one after another, roughly
   10–20 minutes each on a T4 (about 1–1.5 h in total).
   - After a disconnect, re-run Steps 1–4 and then Step 6.
   - Don't run the appendix.
4. **Download** `MyDrive/MAQAM_AI_v3/export/maqam_v3_round2_runs.zip` into the project's `dist/`.
5. **Locally, in the research Python environment:**
   ```powershell
   python -m src.v3.import_runs dist/maqam_v3_round2_runs.zip --dry-run
   python -m src.v3.import_runs dist/maqam_v3_round2_runs.zip
   foreach ($r in 'v3_main_s43','v3_modulation_s42','v3_modulation_s43','v3_stretch_moderate_s42','v3_stretch_moderate_s43') { python -m src.v3.evaluate --checkpoint models/v3/$r/best.pt }
   python -m src.v3.compare --runs v3_main v3_main_s43 v3_modulation_s42 v3_modulation_s43 v3_stretch_moderate_s42 v3_stretch_moderate_s43 --out models/v3/comparison_round2
   ```
   Read `models/v3/comparison_round2/COMPARE.md` and apply the checks in section 3.
6. **Build and share the round-2 listening test.** Use the lower-bits seed of each family; the
   example names below are placeholders.
   ```powershell
   python -m src.v3.round2_listening --runs v3_main v3_modulation_s42 v3_stretch_moderate_s43
   python -m src.v3.share_listening --package models/v3/listening_round2/package --output dist/MAQAM_AI_listening_test_round2.zip --manifest models/v3/listening_round2/share_manifest.json
   ```
   Send `dist/MAQAM_AI_listening_test_round2.zip` (about 38 MB) to at least 3 listeners, including
   the Arabic-music expert. Never share anything from `models/`.
7. **Analyse the returned sheets:**
   ```powershell
   python -m src.v3.listening_analysis --key models/v3/listening_round2/package/PRIVATE_answer_key.json --ratings ratings2/a.csv ratings2/b.csv ratings2/c.csv --candidate v3_modulation_s42 --baseline v3_main
   python -m src.v3.listening_analysis --key models/v3/listening_round2/package/PRIVATE_answer_key.json --ratings ratings2/a.csv ratings2/b.csv ratings2/c.csv --candidate v3_modulation_s42 --baseline lstm_v1 --out models/v3/listening_round2/package/analysis_vs_v1
   ```

## 5. Tests and checks

| Check | Result |
|---|---|
| Research suite (`python -m unittest discover -s tests`) | 181 passed, 1 skipped (FastAPI test, outside the backend venv) |
| Backend venv: API tests + v3 serving/evaluate + round-2 tests | 17 + 18 passed (1 SciPy-only test skipped) |
| New `tests/test_v3_round2.py` | import safety and refusals, round-2 criteria and blinding filter, analysis by background, configs change one thing each, notebook protects round 1 |
| Notebook 07 simulated end to end (Drive stubbed, Step 6 at smoke size) | passed: resume after a simulated disconnect, five runs, export without the stand-in `v3_main`, import, second import refused |
| Real-size configs (988,039 parameters, batch 32, window 256), 4 CPU steps each, uninterrupted vs interrupted + resumed | all five identical, weights bit for bit |
| Round-2 listening dry run (existing runs as stand-ins, scratch output) | 40 stimuli; round-1 audio reproduced 24/24; blind ZIP valid; analysis runs |
| Round-1 listening ZIP rebuild | same sha256 (75cc7463…) |
| Bundle integrity | 20/20 files match the manifest and the sources; no test files |

**GPU caveat:** CUDA isn't available on this computer, so the GPU path itself runs first in
Step 5 on Colab, before any real training. The only new code since the successful round-1 GPU
runs is the window sampler, which runs in NumPy on the CPU side and is tested.

## 6. Remaining work
- **Phase 4 Priority 1, drift diagnosis** (not started). Planned:
  - teacher-forced vs free-running pitch-class probabilities by position, up to 64 events;
  - context calibration (next-note rare mass given recent rare notes: human data vs model);
  - decoding sensitivity (temperature, register guard);
  - phrase position, register and repetition by position;
  - plots.
  The 64-event human continuation exists for 94 of the 106 validation tasks.
- **Scheduled sampling / exposure-bias mitigation:** not implemented. It should wait for the
  drift diagnosis, and for round 2 to show whether data-side fixes are enough.
- **Final research summary and submission checklist** (Phase 4 Priority 7): not yet written.
- **Listening ratings** for round 1 and round 2.

## 7. Recommended experiment order
1. Run all five round-2 runs now (one Colab session).
2. While they train, collect the round-1 ratings and run the drift diagnosis locally.
3. Evaluate round 2, then build and send the round-2 listening test.
4. Only if `v3_modulation` doesn't reduce drift: prepare a scheduled-sampling run as round 3.

## 8. Next actions for you
Steps 1–6 of section 4 are done: trained, imported, evaluated, compared, and the listening package
is built.
1. Send `dist/MAQAM_AI_listening_test_round2.zip` to at least 3 listeners, including the
   Arabic-music expert.
2. When the sheets come back, run section 4, step 7, with `--candidate v3_stretch_moderate_s42`
   and again with `--candidate v3_modulation_s42`, each against `v3_main` and against `lstm_v1`.
3. Give Aya `dist/MAQAM_AI_models_for_Aya.zip` and `dist/MAQAM_AI_code_snapshot.zip` privately,
   with `TEAM_HANDOFF.md`.
4. Next research step: the drift diagnosis (Priority 1), now better motivated because the
   data-side fix (`v3_modulation`) failed.
