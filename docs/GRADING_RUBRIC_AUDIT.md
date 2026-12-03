# Grading rubric audit (EECE 490/690 application rubric)

*Self-assessment, updated 2026-12-03 (preliminary musician survey added; scores unchanged), against the 13 application criteria (0 / 1 / 3 / 5).*

**How the scores were set:**
- Scores are deliberately conservative: 5 only where the specific check for full credit has been verified.
- A check blocked by private access stays open and is scored at the level we can prove.
- The instructor's 35 team points and the individual 10 presentation points are not estimated.
- File-by-file evidence and commands: [EVIDENCE_INDEX.md](EVIDENCE_INDEX.md). Previous version (2026-12-01): git history.

**Context for every criterion:**
- The **product model** is LSTM v3 `v3_stretch_moderate_s42`, chosen on **validation** evidence
  ([FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md)).
- The **frozen, once-only test benchmark** ([FINAL_EVALUATION.md](FINAL_EVALUATION.md)) compared LSTM v1, LSTM v2 and two n-grams.
  v3 was **not** in it, so test-set claims apply to LSTM v1 only.

| # | Criterion | Provisional | Main evidence | Change since 2026-12-01 |
|---|---|---|---|---|
| 1 | User and problem | **1** | named user and task; two musicians' survey responses; no traced real-musician workflow | survey added; score unchanged (no workflow traced) |
| 2 | Definition of success | **3** | metrics tied to the musician's outcome; decision rules fixed before results; no observed acceptance condition | final-selection rules pre-registered |
| 3 | Current alternative | **3** | n-gram vs LSTM v1 on identical tasks, seeds and decoding, validation and test; paired CIs | product (v3) not directly compared with the visible n-gram (§3) |
| 4 | ML design decision | **5** | controlled ablations; isolation of what v3 adds (rhythm/articulation); combinations rejected; simplest adequate design kept | strengthened |
| 5 | Data and test validity | **5** | performance/leakage-group splits; training-only statistics; direct leakage audit; test guard; v3 selection on validation only | v3 selection added |
| 6 | Measured user outcome | **3** | held-out comparisons with counts and CIs (v1 on test; v3 on validation); musician survey n = 2: 2/2 usable with minor editing | survey added; score unchanged (n = 2, samples not mapped to models) |
| 7 | Failure analysis | **5** | Bayati colour fading measured; five mitigations tested; remaining rate and human action stated | +2 mitigations tested (reranking, model combination) |
| 8 | Approved constraint | **5** | learning curves under scarce data with replicates; CPU latency measured | CPU latency re-measured with the v3 default |
| 9 | Responsible ML | **5** | three topics with evidence; most consequential risk audited; mitigation tested and rejected; residual risk | dataset permission documented |
| 10 | Working application | **3** (5 open) | complete workflow verified by browser and API tests; reviewer fresh task needs checkpoint access | re-verified with v3 default |
| 11 | End-to-end reliability | **5** | 54 ordinary/difficult/invalid/operational cases, repeated use, missing-artifact refusal | re-run 54/54 with v3 default |
| 12 | Recommendation and depth | **5** | decisions traced from finding → follow-up test → recommendation | v1 → v3 decision traced |
| 13 | Independent reproduction | **3** (5 open) | commands, manifest hashes, frozen inputs; internal re-run identical; independent re-run needs access | v3 checkpoint added to the manifest |
| | **Raw total** | **51 / 65** | **scaled: 51 × 55/65 ≈ 43.2 / 55** | unchanged |

**Where a reviewer could reasonably score us lower:**
1. **Criteria 3, 6 and 12:** the product model is not the model that passed the frozen test.
2. **Criterion 6:** the listener outcome is two respondents, and samples are not yet mapped to models.
3. **Criterion 8:** if latency rather than data scarcity is taken as the approved constraint, the evidence is a measurement,
   not a trade-off study.

---

## 1. User and problem — provisional 1

**Requires:**
- a named user and task (1);
- one real case traced through the current workflow, with its decision and consequence (3);
- representative records showing who faces the problem, how often, and the cost (5).

**Evidence:**
- **User:** composers and students of Arabic music facing a creative block in Rast or Bayati (README, reviewer guide).
- **Current workflow** (improvise by ear, ask a teacher, consult recordings; Western tools ignore maqam): this is **our
  hypothesis**. No interview or observation has been recorded.
- **Survey (2026-12-03):** two musicians (oud, qanun; one with nine years' experience) rated continuations and found them usable
  with minor editing ([MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md)). This is user feedback on the output, not a traced workflow.
- **Expert contacts:** the dataset author's advice ([EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md)) concerns data and evaluation, and
  Prof. Bakarji's review concerns output quality. Neither is user-workflow evidence.

**Missing for 3:**
- Trace one real musician's case using the guide below, and record the answers in `docs/user_evidence/`.

**Interview / observation guide (15 min):**
1. When did you last get stuck continuing a melody in a maqam? Which maqam?
2. What did you do next, step by step, and how long did it take?
3. What decided which continuation you kept?
4. What did it cost you (time, abandoned pieces, need for a teacher)?
5. How often does this happen per month?
6. *[After 5 min with the studio on their own melody]* Was any suggestion usable as is, usable after editing, or useless? Why?
7. What would make you stop trusting it?

## 2. Definition of success — provisional 3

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

**Missing for 5:**
- An observable acceptance condition from the workflow, measured with users. For example: "a musician keeps or edits at least
  one of four continuations in ≥ 50% of sessions".
- No threshold is invented without user evidence.

## 3. Current alternative — provisional 3

**Evidence:**
- **Comparator:** the order-4 Kneser–Ney n-gram and the pitch × interval product n-gram (the strongest n-gram we built; it is the
  studio's visible baseline).
- **Same conditions:** the same 106 validation / 100 test tasks, 3 seeds and identical decoding, with paired
  performance-bootstrap CIs.
- **Test (once):** LSTM v1 − pitch n-gram **−0.260 [−0.340, −0.161]**; LSTM v1 − pitch × interval **−0.155 [−0.219, −0.059]**.
- **Fairness:** the n-gram order was chosen by its own validation rule; prediction and generation are reported separately.

**Honest limits:**
- **Product vs visible baseline:** the product model (v3) was compared with v1 on validation (64 events, 3 seeds), and v1 with
  the n-grams on validation and test (32 events). **No direct paired comparison of v3 vs the pitch × interval n-gram exists.** The
  two studies use different lengths, so their distances cannot simply be chained.
  - **To close it** (validation only, ≈ 5 min CPU): add `{"name": "ngram_pi", "kind": "ngram_pi"}` to a spec file and run
    `python -m src.final_selection.study full`.
- **Not the musician's current practice:** the n-gram is not what a musician does today. Human continuations serve as the
  reference, but a musician's own continuation of *their* melody has not been compared with the tool.

**Missing for 5:**
- Implement or observe the current practice and compare.

## 4. ML design decision — provisional 5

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

## 5. Data and test validity — provisional 5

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

## 6. Measured user outcome — provisional 3

**Evidence:**
- **v1 vs n-gram** (validation 106 tasks and test 100 tasks, 3 seeds, counts and CIs): see §3.
- **Product v3 on validation** (106 tasks × 3 seeds × 64 events):
  - pitch distance 0.123 [0.102, 0.240] and rhythm distance 0.884, against v1's 0.217 and 1.442;
  - Bayati colour 6.0% vs human 15.1%.
- **Expert review:** Prof. Bakarji confirmed the earlier outputs informally (unblinded).
- **Musician survey (2026-12-03, n = 2):** two musicians (an oud player and a qanun player) rated one Rast and one Bayati prompt with three anonymous samples each: both said the continuations were **usable with minor editing (2/2)**; mean maqam authenticity 4.92/5, coherence 4.17, continuity 4.17, rhythm 4.00 (12 ratings each). Samples are not yet mapped to models, so these are not v3-specific scores ([MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md);
  `python docs/user_evidence/verify_survey.py`).

**Caveats:**
- **v3's held-out data was also used for selection.** Its validation numbers are selection evidence, not an independent final test.
- **Usefulness is self-reported by two people:** no export, editing task or time saving was observed, and the exact audio behind
  each anonymous sample is not verified against an answer key.

**Missing for 5:**
- an observed acceptance condition (a musician keeping or editing a continuation in a real task);
- listener ratings from ≥ 3 raters with samples mapped to models.

## 7. Failure analysis — provisional 5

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

## 8. Approved constraint — provisional 5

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

## 9. Responsible ML — provisional 5

- **Three topics with project evidence:** cultural representation; copyright, licensing and memorization; human control and
  misleading output.
- **Most consequential risk:** a wrong maqam presented as authoritative.
  - **Audit:** 106 prompts × 2 labels.
  - **Candidate detector:** tested and rejected (74.5% accuracy, 14–33% false alarms).
  - Residual risk and affected users are documented ([RESPONSIBLE_ML.md](RESPONSIBLE_ML.md)).
- **Licensing:** the dataset author approved and recommended our use of the Taqāsīm dataset (email, 28 Oct 2026). Redistribution
  is not covered, so data and checkpoints stay private.

## 10. Working application — provisional 3 (5 open for the reviewer)

- **Workflow verified on 2026-12-02:** upload → validation → tonic hint → generation (v3 default, 1–4 threads) → piano roll →
  playback, tuning and vibrato A/B → MIDI/WAV.
- **Tests:** 12 browser tests against the live backend; 37 backend tests.
- **Fresh representative task:** [REVIEWER_GUIDE.md §2](REVIEWER_GUIDE.md), with a measured expected result. It needs the private
  checkpoints (§5 there), so the 5-point check stays open.

## 11. End-to-end reliability — provisional 5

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

## 12. Recommendation and depth — provisional 5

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

## 13. Independent reproduction — provisional 3 (5 open)

- **Records:** commands for every result, frozen manifests and hashes ([REVIEWER_ARTIFACT_MANIFEST.json](REVIEWER_ARTIFACT_MANIFEST.json),
  now including the v3 product checkpoint), and records with seeds and git commit.
- **Internal re-run:** the main comparison, re-run from a clean commit (53f5e7e), reproduced every number exactly.
- **Final selection study:** reproducible with the commands in [EVIDENCE_INDEX.md](EVIDENCE_INDEX.md) row 4.
- **Rebuilt artifacts:** the pitch × interval n-gram and vibrato profile were rebuilt on 2026-12-02. They reproduced the
  documented selection numbers and identical profile content (`python -m src.verify_setup`).
- **Still open:** an independent reviewer re-run needs the private checkpoints or retraining. The dataset author approved our use,
  but redistribution is not covered.
