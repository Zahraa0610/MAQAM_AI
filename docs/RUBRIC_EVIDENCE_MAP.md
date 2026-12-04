# Rubric evidence map (EECE 490/690 application rubric)

*Updated 2026-12-04. Replaces the former `GRADING_RUBRIC_AUDIT.md`. This document maps project evidence to each of the 13 official
criteria. **It contains no self-assigned scores or grade predictions;** grading is done by the instructor and the grading agent.*

For each criterion it lists the evidence, the exact files, how to verify it, the actual findings, the known limitations, and the checks
that still need independent reviewer verification. Per-criterion commands are also in [EVIDENCE_INDEX.md](EVIDENCE_INDEX.md); the first
ten minutes are in [REVIEWER_GUIDE.md](REVIEWER_GUIDE.md).

**Context for every criterion:**
- The **product model** is Experimental LSTM v3 `v3_stretch_moderate_s42`, chosen on **validation** evidence
  ([FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md)).
- The **frozen, once-only test benchmark** ([FINAL_EVALUATION.md](FINAL_EVALUATION.md)) compared LSTM v1, LSTM v2 and two n-grams.
  v3 was **not** in it, so test-set claims apply to LSTM v1 only.

## Summary: evidence, verification and open checks

| # | Criterion | Main evidence | How to verify | Open for independent verification |
|---|---|---|---|---|
| 1 | User and problem | README; [REVIEWER_GUIDE.md §1](REVIEWER_GUIDE.md); two-musician survey ([user_evidence/](user_evidence/MUSICIAN_EVALUATION_RESULTS.md)) | read | No traced real-musician workflow; the current-workflow description is a hypothesis |
| 2 | Definition of success | Metrics in [FINAL_EVALUATION.md §1](FINAL_EVALUATION.md); acceptance condition (slide 2) with survey result 2/2; rules fixed in advance in `configs/final_selection/` | `python docs/user_evidence/verify_survey.py` | Condition self-reported by 2 people; no observed keep/edit action |
| 3 | Current alternative | [FINAL_EVALUATION.md §3, §5](FINAL_EVALUATION.md): same tasks, seeds, decoding; paired CIs | `python -m src.final_evaluation --split validation --output <new folder>` | No direct v3 vs pitch × interval comparison; human practice not measured |
| 4 | ML design decision | [FINAL_MODEL_SELECTION_STUDY.md §4](FINAL_MODEL_SELECTION_STUDY.md) isolation test; [DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md) | `python -m src.final_selection.study full --specs configs/final_selection/full_validation.json --out <name>` | — |
| 5 | Data and test validity | `src/validity_audit.py`; frozen manifests; test guard | `python -m src.validity_audit`; `python -m unittest tests.test_final_evaluation tests.test_final_selection` | v3 has validation evidence only (by design) |
| 6 | Measured user outcome | Test comparison with counts and CIs; v3 validation; musician survey (n = 2) | as rows 2–3 | Survey samples not mapped to models; no direct v3 vs pitch × interval comparison |
| 7 | Failure analysis | Bayati colour fade; five mitigations tested ([v3_scheduled_sampling.md](v3_scheduled_sampling.md), [FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md)) | `models/v3/finetune_comparison/COMPARISON.md` (private) | — |
| 8 | Approved constraint (scarce labelled data) | [DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md); CPU latency in [RELIABILITY_TEST_REPORT.md §0](RELIABILITY_TEST_REPORT.md) | `python -m src.data_efficiency subsets`, then `ngrams` | Two LSTM repeats per fraction |
| 9 | Responsible ML | [RESPONSIBLE_ML.md](RESPONSIBLE_ML.md) | `python -m src.maqam_check_audit`; `python -m src.memorization_audit` | v3 not in the copying audit |
| 10 | Working application | Hosted studio; [REVIEWER_GUIDE.md §2](REVIEWER_GUIDE.md); browser tests | Fresh task on <https://maqam-ai-d5qf.onrender.com/#/studio> | Fresh task by an independent reviewer |
| 11 | End-to-end reliability | [RELIABILITY_TEST_REPORT.md](RELIABILITY_TEST_REPORT.md): 54 cases incl. repeated use and missing checkpoints | `python -m src.reliability_check --output <new folder>` | Hosted service not benchmarked |
| 12 | Recommendation and depth | [FINAL_MODEL_SELECTION_STUDY.md §2, §7–§9](FINAL_MODEL_SELECTION_STUDY.md); decision traces below | read | Larger blinded listening study |
| 13 | Independent reproduction | [REVIEWER_ARTIFACT_MANIFEST.json](REVIEWER_ARTIFACT_MANIFEST.json); `src/verify_setup.py`; internal rerun identical | [REVIEWER_GUIDE.md §4](REVIEWER_GUIDE.md) | Independent rerun (needs checkpoint access, [REVIEWER_GUIDE.md §5](REVIEWER_GUIDE.md)) |

---

## 1. User and problem

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Names a user and a task; traces one real case through the current workflow, identifying the decision and its consequence; representative records, observations or credible published evidence establish who faces the problem, how often it matters and what the current process costs.

**Evidence:**
- **User:** composers and students of Arabic music facing a creative block in Rast or Bayati (README, reviewer guide).
- **Current workflow** (improvise by ear, ask a teacher, consult recordings; Western tools ignore maqam): this is **our
  hypothesis**. No interview or observation has been recorded.
- **Survey (2026-12-03):** two musicians (oud, qanun; one with nine years' experience) rated continuations and found them usable
  with minor editing ([MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md)). This is user feedback on the output, not a traced workflow.
- **Expert contacts:** the dataset author's advice ([EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md)) concerns data and evaluation, and
  Prof. Bakarji's review concerns output quality. Neither is user-workflow evidence.

**Not yet established:**
- Trace one real musician's case using the guide below, and record the answers in `docs/user_evidence/`.

**Interview / observation guide (15 min):**
1. When did you last get stuck continuing a melody in a maqam? Which maqam?
2. What did you do next, step by step, and how long did it take?
3. What decided which continuation you kept?
4. What did it cost you (time, abandoned pieces, need for a teacher)?
5. How often does this happen per month?
6. *[After 5 min with the studio on their own melody]* Was any suggestion usable as is, usable after editing, or useless? Why?
7. What would make you stop trusting it?

## 2. Definition of success

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Names a metric; explains how it reflects a user outcome and why different errors matter; defines an observable acceptance condition, justified from the workflow, and explains what outcome would make the tool worth using.

**Evidence:**
- **What the musician needs:** continuations that sound like the chosen maqam, join the input, and are not copies.
- **Pitch metrics:** distance of continuation statistics to the musicians' own continuations of the same prompts (14 statistics),
  maqam pitch-class fit and Bayati colour, copying, and teacher-forced pitch bits/note.
- **Rhythm metrics:** for the product decision, 6 playback rhythm statistics were added. They include pace error and detached
  articulation, because rhythm is where v1 and v3 differ most.
- **Why different errors matter:** leaving the maqam or copying is worse than a dull but plausible line.
- **Rules fixed in advance:**
  - [configs/final_selection/study_v1.json](../configs/final_selection/study_v1.json), written before any result;
  - [FINAL_EVALUATION.md](FINAL_EVALUATION.md) manifest;
  - [v3_experiment.md](v3_experiment.md) listening rule.

**User-facing condition (presentation slide 2):** "a musician finds at least one continuation worth keeping or editing". In the
2026-12-03 survey, 2/2 musicians reported continuations usable with minor editing ([MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md) §6).
This is self-reported; no keep/edit action was observed, and no threshold was fixed before the survey.

**Not yet established:**
- An observable acceptance condition from the workflow, measured with users. For example: "a musician keeps or edits at least
  one of four continuations in ≥ 50% of sessions".
- No numerical threshold was fixed before collecting user evidence, and none is invented here.

## 3. Current alternative

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Runs a simple baseline; compares a credible baseline and an ML approach on the same eligible cases and metric; implements the current practice or a justified substitute fairly and checks whether settings, information or effort explain the difference.

**Evidence:**
- **Comparator:** the order-4 Kneser–Ney n-gram and the pitch × interval product n-gram (the strongest n-gram we built; it is the
  studio's visible baseline).
- **Same conditions:** the same 106 validation / 100 test tasks, 3 seeds and identical decoding, with paired
  performance-bootstrap CIs.
- **Test (once):** LSTM v1 − pitch n-gram **−0.260 [−0.340, −0.161]**; LSTM v1 − pitch × interval **−0.155 [−0.219, −0.059]**.
- **Fairness:** the n-gram order was chosen by its own validation rule; prediction and generation are reported separately.

**Limitations:**
- **Product vs visible baseline:** the product model (v3) was compared with v1 on validation (64 events, 3 seeds), and v1 with
  the n-grams on validation and test (32 events). **No direct paired comparison of v3 vs the pitch × interval n-gram exists.** The
  two studies use different lengths, so their distances cannot simply be chained.
  - **To close it** (validation only, ≈ 5 min CPU): add `{"name": "ngram_pi", "kind": "ngram_pi"}` to a spec file and run
    `python -m src.final_selection.study full`.
- **Not the musician's current practice:** the n-gram is not what a musician does today. Human continuations serve as the
  reference, but a musician's own continuation of *their* melody has not been compared with the tool.

**Not yet established:**
- Implement or observe the current practice and compare.

## 4. ML design decision

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Describes a design choice; uses a controlled comparison or targeted diagnostic to explain a consequential choice; isolates what the design adds and justifies the simplest adequate design by the measured gain, cost or lack of benefit.

- **Isolation of what v3 adds** ([FINAL_MODEL_SELECTION_STUDY.md §1, §4](FINAL_MODEL_SELECTION_STUDY.md)):
  - **Hybrid test:** v3 kept the rhythm and articulation while v1 chose the pitches. The hybrid's rhythm statistics become v3's
    (0.915 vs v3 0.884 vs v1 1.442).
  - **Size of the gaps:** the v1 − v3 gap is mostly rhythm (+0.558 [+0.435, +0.655]), not pitch (+0.094 [−0.022, +0.217]).
    v1 has 3% detached notes, against 26% for musicians and 23% for v3.
- **Simplest adequate design:**
  - Combining v3 with v1 or the n-gram improved teacher-forced pitch prediction (1.763 → 1.579–1.689 bits/note), but not
    generation. No variant met the pre-registered rule, so plain v3 was kept.
  - top-p 0.95 and T = 0.9 increased loops.
- **Earlier decisions:**
  - N = 4 by the paired one-SE rule;
  - pitch vs direction vs interval vs product representation;
  - v1 vs v2 (better perplexity, no better generation);
  - v3 ablations (time-stretch, tempo, modulation oversampling, scheduled sampling).

## 5. Data and test validity

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Identifies the data source and split; traces preparation and labels and separates training, selection and final testing by the correct unit; checks the main leakage or selection risk directly and shows that evaluation inputs match information available at the point of use.

- **Splits:** 179 performances, 139/20/20 by maqam × group × instrument cell, with duplicates and related passages grouped.
  The 106 validation and 100 test tasks are frozen with content hashes.
- **Training-only fitting:** vocabularies, duration edges, profiles, motion emissions and the vibrato profile are fitted on
  training only.
- **Direct audit** (`src/validity_audit.py`):
  - 0 duplicate files;
  - 0 of 164 groups span splits;
  - held-out passages shared with training (max 28 intervals) are no longer than those shared between unrelated training
    performances (30).
- **Test guard:** 2 approvers plus the manifest hash; outputs are never overwritten.
- **v3 product selection:** validation only. The study code refuses non-validation tasks (`tests/test_final_selection.py`), and
  the test performances were never read.
- **Point of use:** inference sees only the uploaded melody and user settings.

## 6. Measured user outcome

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Reports a result; measures the task outcome against the baseline on representative held-out cases with counts and the size of the difference; shows whether the outcome meets the acceptance condition and quantifies uncertainty where it could change the decision.

**Evidence:**
- **v1 vs n-gram** (validation 106 tasks and test 100 tasks, 3 seeds, counts and CIs): see §3.
- **Product v3 on validation** (106 tasks × 3 seeds × 64 events):
  - pitch distance 0.123 [0.102, 0.240] and rhythm distance 0.884, against v1's 0.217 and 1.442;
  - Bayati colour 6.0% vs human 15.1%.
- **Expert review:** Prof. Bakarji confirmed the earlier outputs informally (unblinded).
- **Musician survey (2026-12-03, n = 2):** two musicians (an oud player and a qanun player) rated one Rast and one Bayati prompt with three anonymous samples each: both said the continuations were **usable with minor editing (2/2)**; mean maqam authenticity 4.92/5, coherence 4.17, continuity 4.17, rhythm 4.00 (12 ratings each). Samples are not yet mapped to models, so these are not v3-specific ratings ([MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md);
  `python docs/user_evidence/verify_survey.py`).

**Caveats:**
- **v3's held-out data was also used for selection.** Its validation numbers are selection evidence, not an independent final test.
- **Usefulness is self-reported by two people:** no export, editing task or time saving was observed, and the exact audio behind
  each anonymous sample is not verified against an answer key.

**Not yet established:**
- an observed acceptance condition (a musician keeping or editing a continuation in a real task);
- listener ratings from ≥ 3 raters with samples mapped to models.

## 7. Failure analysis

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Shows a concrete error; measures an important failure pattern and its consequence; tests a plausible cause or mitigation on additional cases, measures the remaining failure rate and identifies when human action is necessary.

- **Failure:** Bayati's characteristic colours fade in free generation, in every model (v3 6.0% vs human 15.1% over 64 events).
  Register drift and loops appear at low temperature, and wrong maqam labels go undetected.
- **Cause tested:** teacher-forced v3 predicts the colour near the actual rate, so the fade is exposure bias, not missing knowledge.
- **Mitigations tested** (each against a pre-registered rule):
  1. modulation oversampling — failed;
  2. scheduled sampling vs a matched control — not supported;
  3. chunked reranking — FAIL: loops 20% → 46%;
  4. model combination — no gain, and it lowered colour;
  5. temperature — trades fading for loops or foreign notes.
- **Remaining rate and human action:** colour stays at roughly 40% of the human rate. Users should reject or edit continuations
  that leave the maqam, lose its colour, loop, or drift ([RESPONSIBLE_ML.md](RESPONSIBLE_ML.md)).

## 8. Approved constraint

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Identifies the approved constraint; measures it under a realistic condition and reports the effect on quality or usability; tests a difficult condition or operating limit and uses the trade-off to specify where the system remains useful.

**Limited maqam-labelled data** ([DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md)):
- nested, leakage-aware subsets of 25–100%, n-grams × 5 draws and LSTM × 2 runs;
- pitch × interval on 25% of the data matches the pitch n-gram on 100%;
- rare notes suffer most from scarcity.

**Operating limit — CPU-only latency** (2026-12-02, Windows 11 laptop, v3 default):
- 0.13 s for 32 events × 1 continuation; 0.42 s for 32 × 4;
- 0.72 s for the largest request (64 × 4) ([RELIABILITY_TEST_REPORT.md §0](RELIABILITY_TEST_REPORT.md)).

**Where the system stays useful:**
- Rast and Bayati, 16–48 events.
- Quality is weakest for long Bayati continuations.

## 9. Responsible ML

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Links a risk to the system; examines three responsible-ML topics with system evidence and who could be harmed; checks the most consequential risk with cases, measurements or a design audit and shows what protection works and what risk remains.

- **Three topics with project evidence:** cultural representation; copyright, licensing and memorization; human control and
  misleading output.
- **Most consequential risk:** a wrong maqam presented as authoritative.
  - **Audit:** 106 prompts × 2 labels.
  - **Candidate detector:** tested and rejected (74.5% accuracy, 14–33% false alarms).
  - Residual risk and affected users are documented ([RESPONSIBLE_ML.md](RESPONSIBLE_ML.md)).
- **Licensing:** the dataset author approved and recommended our use of the Taqāsīm dataset (email, 28 Oct 2026). Redistribution
  is not covered, so data and checkpoints stay private.

## 10. Working application

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Demonstrates a component; runs the complete workflow on a representative task; the reviewer completes a fresh, representative task through the interface and verifies the output against an expected result.

- **Workflow verified on 2026-12-02:** upload → validation → tonic hint → generation (v3 default, 1–4 threads) → piano roll →
  playback, tuning and vibrato A/B → MIDI/WAV.
- **Recorded demonstration:** [demonstration/MAQAM_AI_Demo.mp4](demonstration/MAQAM_AI_Demo.mp4) (1:36) shows the hosted studio: upload → maqam and tonic → generation with the LSTM (4 threads) → pace matching and maqam tuning → playback → MIDI and WAV export. Timestamps: [demonstration/README.md](demonstration/README.md). It does not show the n-gram baseline or the difficult cases.
- **Tests:** 12 browser tests against the live backend; 37 backend tests.
- **Fresh representative task:** [REVIEWER_GUIDE.md §2](REVIEWER_GUIDE.md), with a measured expected result. The hosted studio
  (<https://maqam-ai-d5qf.onrender.com/#/studio>) lets a reviewer do it without private checkpoints; it has not yet been done by an
  independent reviewer.

## 11. End-to-end reliability

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Shows one successful run; tests the complete workflow on ordinary and difficult inputs with expected and observed behaviour; checks repeated use and a credible operational failure and verifies recovery, refusal or handoff.

**Re-run with the v3 default** (`models/reliability_v2_final/`): **54/54 as expected**.

| Kind | Cases |
|---|---|
| Ordinary | 28: all 6 models × 2 maqams + synthetic |
| Difficult | 12 |
| Invalid | 12 |
| Repeated use | 20 identical requests → 1 distinct output, median 0.17 s |
| Operational | checkpoints/data missing → health 200, generation disabled, 503, UI disables generation |

- Every response's MIDI, tuned MIDI and vibrato MIDI are decoded and checked.
- **Not implemented:** a server-side timeout (the workload is bounded instead).

## 12. Recommendation and depth

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Recommends use or further work; identifies who should use the system, under which conditions, and when to retain the current method; traces a consequential decision through an initial finding, a follow-up test and its effect on the recommendation.

**Recommendation:**
- **Use:** MAQAM AI as an idea generator for Rast/Bayati sketches of 16–48 events, with **MAQAM AI — LSTM (v3)**, T = 1.0, the
  register guard and 12-tone playback by default.
- **Workflow:** listen to several threads and keep the human decision.
- **Fallback:** LSTM v1, the model evaluated on the frozen test set, one configuration switch away.
- **Do not use it for:** maqam intonation reference, other maqams, polyphonic input, or long continuations without editing.
- **Withdraw v3 as the default** if listeners or the expert prefer the n-gram or v1, or find v3 musically unacceptable.

**Decision traced (product model):**
1. **Initial finding:** v3 predicts pitch better and follows tempo (validation), and the team preferred its sound.
2. **Follow-up:** a controlled study with pre-registered rules. It covered checkpoints, decoding, the v1-pitch/v3-rhythm
   isolation and model combinations.
3. **Result:** the difference is mostly rhythm and articulation, and the combinations add nothing.
4. **Effect on the recommendation:** v3 becomes the product default, v1 is kept as the fallback, and the v3 pace-matching default
   is changed to off because v3's own timing is closer to the human pace.

**Other traces:**
- **n-gram representation:** professor's feedback → direction → interval → product → added as the baseline.
- **Temperature:** sweep → band 1.0–1.1 → default 1.0.

## 13. Independent reproduction

> **Official criterion (paraphrased from the EECE 490/690 application rubric):** Provides a partial route to check the result; explains how to check it and links the comparison to inputs, settings, records and contributors; an independent rerun from the reviewed version recovers the main comparison within a justified tolerance.

- **Records:** commands for every result, frozen manifests and hashes ([REVIEWER_ARTIFACT_MANIFEST.json](REVIEWER_ARTIFACT_MANIFEST.json),
  now including the v3 product checkpoint), and records with seeds and git commit.
- **Internal re-run:** the main comparison, re-run from a clean commit (53f5e7e), reproduced every number exactly.
- **Final selection study:** reproducible with the commands in [EVIDENCE_INDEX.md](EVIDENCE_INDEX.md) row 4.
- **Rebuilt artifacts:** the pitch × interval n-gram and vibrato profile were rebuilt on 2026-12-02. They reproduced the
  documented selection numbers and identical profile content (`python -m src.verify_setup`).
- **Still open:** an independent reviewer re-run needs the private checkpoints or retraining. The dataset author approved our use,
  but redistribution is not covered.
