# Evidence index for the 13 application-rubric criteria

*Updated 2026-12-04. One row per criterion: where the evidence is, the key result, and how to check it. Findings, limitations and
open checks per criterion: [RUBRIC_EVIDENCE_MAP.md](RUBRIC_EVIDENCE_MAP.md) (no self-assigned scores). The first ten minutes: [REVIEWER_GUIDE.md](REVIEWER_GUIDE.md).*

**Two models, two kinds of evidence.** Keep these separate when reading the results.

| Model | Role | Evidence | Where |
|---|---|---|---|
| **LSTM v3** (`v3_stretch_moderate_s42`) | Product model (studio default) | validation set only | [FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md) |
| **LSTM v1** | Model evaluated on the frozen test set; internal fallback | validation, plus the one-time test run against the n-grams | [FINAL_EVALUATION.md](FINAL_EVALUATION.md) |

- v3 was never part of the frozen test benchmark.
- The studio's visible baseline is the pitch × interval n-gram.

**Private artifacts.** Commands marked † need the private data or checkpoints, or their rebuild.
- **Data:** the Taqāsīm dataset author approved our use of the data, but redistribution is not covered, so the data stays off GitHub.
- **Access:** see [REVIEWER_GUIDE.md §5](REVIEWER_GUIDE.md).
- **Check first:** `python -m src.verify_setup` lists exactly what is present.

| # | Criterion | Where to look | Key result (with conditions) | Check / reproduce |
|---|---|---|---|---|
| 1 | User and problem | [README](../README.md), [REVIEWER_GUIDE.md §1](REVIEWER_GUIDE.md), [RUBRIC_EVIDENCE_MAP.md §1](RUBRIC_EVIDENCE_MAP.md) (interview guide), [EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md) | User: a composer or student stuck after a phrase in Rast or Bayati. Survey of two musicians (oud, qanun), [MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md). **No recorded user interview or observation** (gap stated). | read only |
| 2 | Definition of success | [FINAL_EVALUATION.md §1](FINAL_EVALUATION.md) (frozen metrics), [configs/final_selection/study_v1.json](../configs/final_selection/study_v1.json) (decision rules fixed before results), [v3_experiment.md §3](v3_experiment.md) | Metrics: distance to human continuations (14 statistics), maqam fit / Bayati colour, copying, pitch bits/note, rhythm statistics. User condition (slide 2): a musician finds at least one continuation worth keeping or editing; survey: 2/2 self-reported "usable with minor editing" ([MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md) §6). Not observed in a real task. | `python docs/user_evidence/verify_survey.py` |
| 3 | Current alternative | [FINAL_EVALUATION.md §3, §5](FINAL_EVALUATION.md), [DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md) | Same 100 test / 106 validation tasks, seeds and decoding. **Test (once):** LSTM v1 − pitch n-gram **−0.260 [−0.340, −0.161]**; v1 − pitch × interval −0.155 [−0.219, −0.059]. | † `python -m src.final_evaluation --split validation --output <new folder>` (≈ 10 min CPU) |
| 4 | ML design decision | [FINAL_MODEL_SELECTION_STUDY.md §1, §4](FINAL_MODEL_SELECTION_STUDY.md), [DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md), [v3_experiment.md](v3_experiment.md), `models/v3/ablation_comparison/` | **Isolation:** v1 pitch + v3 rhythm takes v3's rhythm statistics. The v1 − v3 gap is mostly rhythm (+0.558 [+0.435, +0.655]) rather than pitch (+0.094 [−0.022, +0.217]). **Combinations:** model ensembles gave no gain, so the simpler v3 is kept. **v3 ablations:** removing time-stretch augmentation breaks tempo following. | † `python -m src.final_selection.study full --specs configs/final_selection/full_validation.json --out <name>`, then `python -m src.final_selection.report models/final_selection_v1/<name> --reference v3_sm42 --stretches 1.0 2.0` (≈ 25 min CPU) |
| 5 | Data and test validity | [RESPONSIBLE_ML.md §B](RESPONSIBLE_ML.md), `src/validity_audit.py`, `configs/taqasim_v1/split_freeze.json`, [FINAL_EVALUATION.md §2](FINAL_EVALUATION.md) | **Splits:** 139/20/20 performances, leakage groups kept within one split. **Audit:** 0 duplicates, 0 groups crossing splits. **Test guard:** the test split needs 2 approvers plus a manifest hash. **v3 selection:** validation only; the code refuses non-validation tasks (`tests/test_final_selection.py`). | `python -m src.validity_audit`; `python -m unittest tests.test_final_evaluation tests.test_final_selection` |
| 6 | Measured user outcome | [FINAL_EVALUATION.md §5](FINAL_EVALUATION.md), [FINAL_MODEL_SELECTION_STUDY.md §4.1](FINAL_MODEL_SELECTION_STUDY.md), [MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md) | **Test:** v1 vs n-gram (100 tasks, 3 seeds). **Product v3, validation:** 106 tasks × 3 seeds, pitch distance 0.123 [0.102, 0.240], rhythm 0.884. **Musician survey (n = 2):** 2/2 usable with minor editing; authenticity 4.92/5, rhythm 4.00/5. **Gaps:** survey samples not mapped to models; **no direct paired comparison of v3 vs the pitch × interval n-gram.** | as rows 3–4; `python docs/user_evidence/verify_survey.py` |
| 7 | Failure analysis | [v3_scheduled_sampling.md §2, §11](v3_scheduled_sampling.md), [FINAL_MODEL_SELECTION_STUDY.md §4.3, §4.5](FINAL_MODEL_SELECTION_STUDY.md), [MAQAM_AI_MASTER_REPORT.md §E](MAQAM_AI_MASTER_REPORT.md) | **Failure:** Bayati colour fades (v3 6.0% vs human 15.1%, 64 events). **Mitigations tested, all failed:** modulation oversampling, scheduled sampling, chunked reranking, model combination. **Human action:** reject or edit continuations that lose the maqam. | `models/v3/finetune_comparison/COMPARISON.md`; † `python -m src.rerank_study report` |
| 8 | Approved constraint | [DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md), [RELIABILITY_TEST_REPORT.md](RELIABILITY_TEST_REPORT.md) §0 | **Scarce data:** learning curves 25–100% with replicates. **CPU-only latency (2026-12-02, Windows laptop):** v3, 32 events, 4 continuations, median 0.42 s; worst case (64 events × 4) 0.72 s. | † `python -m src.data_efficiency subsets`, `ngrams` (minutes), `train-lstm --fraction F --rep R` (≈ 2.5 h CPU for 8 runs); `python -m src.reliability_check --output <new folder>` |
| 9 | Responsible ML | [RESPONSIBLE_ML.md](RESPONSIBLE_ML.md), [EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md) (dataset author's email) | **Three topics:** cultural representation, licensing / memorization, human control. **Audited risk:** a wrong maqam label. The detector tested was rejected (74.5% accuracy). **Memorization:** models copy less than human references. | `python -m src.maqam_check_audit`, `python -m src.memorization_audit` † |
| 10 | Working application | [Demo video](demonstration/README.md) (1:36, hosted studio), [README "Run the studio"](../README.md#installation-and-local-run), [REVIEWER_GUIDE.md §2](REVIEWER_GUIDE.md), `app/frontend/e2e/studio.spec.mjs` | **Workflow:** upload → tonic hint → generate (v3 default, 1–4 threads) → piano roll → playback, tuning/vibrato A/B → MIDI/WAV. **Browser tests:** 12/12 against the live backend (2026-12-02). | † two commands in the README, then the fresh task in REVIEWER_GUIDE §2. Hosted option: [deploy/README.md](../deploy/README.md) (Render, private model bundle; live demo <https://maqam-ai-d5qf.onrender.com/#/studio>, free plan sleeps when idle) |
| 11 | End-to-end reliability | [RELIABILITY_TEST_REPORT.md](RELIABILITY_TEST_REPORT.md), `models/reliability_v2_final/REPORT.md` (private) | **54/54 cases** with the v3 default (28 ordinary, 12 difficult, 12 invalid, repeated use, missing artifacts → refusal with 503). 20 identical requests → 1 distinct output. | † `python -m src.reliability_check --output models/reliability_rerun` |
| 12 | Recommendation and depth | [FINAL_MODEL_SELECTION_STUDY.md §2, §7, §8](FINAL_MODEL_SELECTION_STUDY.md), [RUBRIC_EVIDENCE_MAP.md §12](RUBRIC_EVIDENCE_MAP.md) | **Use:** sketching Rast/Bayati continuations of 16–48 events with v3. **Fallback:** v1 config. **Withdraw:** if listeners or the expert reject it. **Traces:** v1 → v3 selection; n-gram representation; temperature. | read only |
| 13 | Independent reproduction | [REVIEWER_ARTIFACT_MANIFEST.json](REVIEWER_ARTIFACT_MANIFEST.json), `src/verify_setup.py`, [FINAL_PROJECT_STATUS.md §3](FINAL_PROJECT_STATUS.md) | Every artifact listed with its SHA-256 (v3 product checkpoint added 2026-12-02). An internal re-run of the main comparison from a clean commit was **identical**. **Open:** the independent reviewer re-run needs private access. | `python -m src.verify_setup`; † `python -m src.final_evaluation --split validation --output <new folder>` (tolerance ±0.005 distance, ±0.0005 bits) |

## Tests (2026-12-02, Windows 11 laptop, CPU only)

| Suite | Command | Result |
|---|---|---|
| Backend API | `python -B -m unittest discover -s app/backend/tests` | 37 / 37 |
| Research (relevant subset) | `python -m unittest tests.test_v3_serving tests.test_microtonal tests.test_playback tests.test_rhythm tests.test_final_selection tests.test_phase2 tests.test_v3 tests.test_motion_ngram` | 106 pass, 1 skipped |
| Frontend unit + build | `npm --prefix app/frontend test`; `npm --prefix app/frontend run build` | 36 / 36, build OK |
| Browser | `npm --prefix app/frontend run test:browser` (both servers running) | 12 / 12 |
| Reliability | `python -m src.reliability_check --output models/reliability_v2_final` | 54 / 54 |
| Artifacts | `python -m src.verify_setup` | all present. Two rebuilt `.gz` n-gram files differ only by gzip timestamp; the rebuild re-derived the documented selection numbers. |

**Not re-run on 2026-12-02:**
- the full research suite (`tests/test_preprocessing.py` rewrites `data/processed/maqam_v1`; 224 tests passed on 2026-12-01);
- the frozen test evaluation (run once on 2026-12-01; never re-run, by design).
