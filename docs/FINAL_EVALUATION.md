# Final evaluation protocol and results

**Status (2026-12-01): manifest approved by Aya Al Daouk and Zahraa Jouny; the confirmatory TEST run was executed once (§5) and its
results are reported unchanged. No setting was changed after it.** No musician ratings were returned, so the documented fallback applies: LSTM v1
stays the default model.

*Update 2026-12-02: the studio default later changed to LSTM v3 (`v3_stretch_moderate_s42`) on validation evidence
([FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md)). v3 was not part of this test; every result below is unchanged.*

**Code:** [src/final_evaluation.py](../src/final_evaluation.py), guard tests in [tests/test_final_evaluation.py](../tests/test_final_evaluation.py).
**Frozen decisions:** [configs/final_evaluation/manifest_v1.json](../configs/final_evaluation/manifest_v1.json).

## 1. What is frozen (manifest_v1)

| Item | Value |
|---|---|
| Benchmark | the 100 frozen test tasks in `configs/taqasim_v1/continuation_tasks.json` (32-event prompts from 20 test performances) |
| Continuation length / seeds | 32 events / 42, 43, 44 |
| Decoding (every model) | studio "balanced": T = 1.0, top-p 1.0, no repetition penalty, register guard ±12 semitones, fixed length |
| Candidates | **LSTM v1** (default, primary), **pitch n-gram N = 4** (baseline, primary comparator), pitch × interval n-gram (N = 4, 4; secondary), LSTM v2 (secondary) |
| Teacher-forced metrics | bits/event, pitch bits/note, pitch top-1, direction top-1 (common 374-event space) |
| Generation metrics | standardized distance to the human continuations over 14 statistics; jump-histogram TVD; rare pitch-class share; Bayati colour; longest copied training run |
| Primary comparison | LSTM v1 − pitch n-gram in distance to human, paired performance bootstrap 95% CI (1,000 draws, seed 42); v1 is supported as the better default if the CI lies below 0, otherwise the result is reported as inconclusive |
| Secondary | LSTM v1 vs pitch × interval; LSTM v2 vs LSTM v1 |
| Not evaluated | maqam tuning and vibrato (playback layers that do not change notes); v3 (experimental, different vocabulary; its own validation reports remain the evidence) |

## 2. Safeguards

- `--split test` refuses to run unless the manifest lists **≥ 2 approvers**, `--confirm` equals the manifest's **SHA-256**, every
  artifact exists and the **output folder is new** (results are never overwritten). Tested in `tests/test_final_evaluation.py`.
- `N.load_dataset` re-verifies the frozen export hashes and the content hash of every task's prompt and reference before anything runs.
- Every run writes the git commit (and whether tracked files were modified), SHA-256 of the manifest, `performances.jsonl`,
  `vocabulary.json`, the task freeze and every checkpoint, plus `per_task.jsonl` and `results.json`.
- Checkpoints that report `test_set_used` are rejected.

## 3. Validation dry run (`models/final_evaluation_v1/validation_dryrun/`)

`python -m src.final_evaluation --split validation --output models/final_evaluation_v1/validation_dryrun` (106 tasks, 20 performances):

| Model | bits/event | pitch bits/note | distance to human (95% CI) | jump TVD | rare PC | Bayati colour |
|---|---|---|---|---|---|---|
| LSTM v1 | 4.142 | 1.942 | 0.162 [0.117, 0.284] | 0.077 | 4.1% | 6.0% |
| LSTM v2 | 4.076 | 1.871 | 0.162 [0.123, 0.298] | 0.094 | 3.3% | 4.4% |
| pitch × interval n-gram | 4.125 | 1.833 | 0.349 [0.287, 0.488] | 0.066 | 7.3% | 9.3% |
| pitch n-gram | 4.698 | 2.145 | 0.478 [0.403, 0.619] | 0.067 | 4.5% | 6.1% |
| human | – | – | 0 | 0 | 7.7% | 13.8% |

Pre-specified comparisons on validation: **LSTM v1 − pitch n-gram −0.316 [−0.383, −0.234]** (v1 closer to human);
LSTM v1 − pitch × interval −0.186 [−0.253, −0.119]; LSTM v2 − LSTM v1 −0.001 [−0.031, +0.041] (inconclusive).

*Consistency check:* the pipeline's teacher-forced LSTM v1 numbers (4.1417 bits/event, 1.9422 pitch bits/note), computed step by step
through the generation scorer, equal the numbers from the training code's own data loader — an independent route to the same result.
A first dry run exposed a bug (LSTM logits were treated as log-probabilities); it was fixed before any test-set use.

## 4. How to run the confirmatory test evaluation (once)

1. Both team members read the manifest and add their names to `approved_by` (and the date to `approved_on`); commit the manifest.
2. `python -c "import hashlib;print(hashlib.sha256(open('configs/final_evaluation/manifest_v1.json','rb').read()).hexdigest())"`
3. `python -m src.final_evaluation --split test --confirm <that hash>` → `models/final_evaluation_v1/test/`.
4. Report the result whatever it is; do not change settings afterwards. A later independent re-run may only reproduce this comparison.

## 5. Results on the test split (run once, 2026-12-01)

`python -m src.final_evaluation --split test --confirm a1e451450a62f8dc952009064c44b9b5938f5cdc3298993325cf808e4081a6ae`
→ `models/final_evaluation_v1/test/` (private). 100 tasks from 20 test performances, seeds 42/43/44, 32 events. Git 222fbee; checkpoint
SHA-256 identical to the validation runs (the frozen models were evaluated).

| Model | bits/event | pitch bits/note | pitch top-1 | distance to human (95% CI) | jump TVD | rare PC | Bayati colour |
|---|---|---|---|---|---|---|---|
| LSTM v1 (default at test time) | 4.146 | 2.006 | 53.3% | **0.146 [0.105, 0.287]** | 0.094 | 4.0% | 5.2% |
| LSTM v2 | 4.086 | 1.942 | 55.0% | 0.149 [0.101, 0.293] | 0.087 | 4.5% | 5.6% |
| pitch × interval n-gram | 4.186 | 1.955 | 56.7% | 0.301 [0.238, 0.425] | 0.089 | 7.7% | 9.1% |
| pitch n-gram (baseline) | 4.712 | 2.245 | 51.8% | 0.406 [0.353, 0.524] | 0.067 | 4.8% | 6.4% |
| human | – | – | – | 0 | 0 | 4.9% | 6.2% |

**Pre-specified comparisons (paired performance bootstrap, 95% CI):**
- **Primary — LSTM v1 − pitch n-gram: −0.260 [−0.340, −0.161] → LSTM v1 closer to human (CI below 0: supported).**
- LSTM v1 − pitch × interval: −0.155 [−0.219, −0.059] → LSTM v1 closer to human.
- LSTM v2 − LSTM v1: +0.003 [−0.038, +0.041] → inconclusive (no reason to change the default).

**Reading:** the validation conclusions replicate on unseen performances: the ranking of all four models is the same, and the
"better prediction ≠ better generation" pattern holds (pitch × interval predicts pitch better than LSTM v1, 1.955 vs 2.006 bits/note,
but generates further from human continuations). Test performances are slightly harder to predict (LSTM v1 pitch 2.006 vs 1.942 on
validation). The human test continuations contain less Bayati colour (6.2%) than the validation ones (13.8%), so on this split the
LSTMs' colour share is close to human; the colour-fading finding rests on the validation and v3 analyses. These are symbolic proxies,
not listening results.
