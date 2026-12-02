# Grading rubric audit (EECE 490/690 application rubric)

*Self-assessment on 2026-12-01 against the 13 application criteria (0 / 1 / 3 / 5). Scores are provisional and deliberately
conservative: full points only where the specific check has been verified. The instructor's 35 team points and the individual
10 presentation points are not estimated.*

| # | Criterion | Provisional | Main evidence |
|---|---|---|---|
| 1 | User and problem | **1** | named user and task; no recorded real-musician workflow yet |
| 2 | Definition of success | **3** | metrics tied to the musician's outcome; pre-registered decision rules; acceptance condition not yet observed with users |
| 3 | Current alternative | **3** | n-gram baseline vs LSTM on identical tasks, seeds and decoding, paired CIs |
| 4 | ML design decision | **5** | controlled order selection, representation and product ablations; simplest adequate design kept |
| 5 | Data and test validity | **5** | performance/leakage-group splits; training-only statistics; direct leakage audit |
| 6 | Measured user outcome | **3** | held-out (validation) comparison with counts and CIs; test run and listener outcome pending |
| 7 | Failure analysis | **5** | Bayati-colour fading measured; three mitigations tested; remaining failure and human action stated |
| 8 | Approved constraint | **5** | learning curves under scarce data with replicates; operating limits stated |
| 9 | Responsible ML | **5** | three topics with evidence; most consequential risk audited; mitigation tested and rejected; residual risk |
| 10 | Working application | **3** (5 open) | complete workflow verified by browser tests; reviewer fresh task prepared, needs checkpoint access |
| 11 | End-to-end reliability | **5** | 54 ordinary/difficult/invalid/operational cases; repeated use; missing-artifact failure → refusal |
| 12 | Recommendation and depth | **5** | decisions traced from finding → follow-up test → recommendation |
| 13 | Independent reproduction | **3** (5 open) | commands, manifest hashes, frozen inputs; internal re-run within tolerance; independent re-run needs access |
| | **Raw total** | **51 / 65** | **scaled: 51 × 55/65 ≈ 43.2 / 55** |

---

## 1. User and problem — provisional 1

- **Requires:** a named user and task (1); one real case traced through the current workflow, its decision and consequence (3);
  representative records showing who faces it, how often, and the cost (5).
- **Evidence:** user = composers and students of Arabic music facing a creative block in Rast/Bayati (proposal, poster, README).
  The workflow description (improvise by ear, ask a teacher, consult recordings; Western tools ignore maqam) is **our hypothesis**:
  no interview, observation or survey has been recorded.
- **Missing for 3:** trace one real musician's case. Use the interview guide below with one composer/student before the presentation
  and record answers in `docs/user_evidence/` (not created yet: no evidence exists).
- **Interview / observation guide (15 min):** (1) When did you last get stuck continuing a melody in a maqam? Which maqam? (2) What did
  you do next, step by step, and how long did it take? (3) What decided which continuation you kept? (4) What did it cost you (time,
  abandoned pieces, need for a teacher)? (5) How often does this happen per month? (6) [After 5 min with the studio on their own
  melody] Was any suggestion usable as-is, usable after editing, or useless? Why? (7) What would make you stop trusting it?

## 2. Definition of success — provisional 3

- **Evidence:** the musician needs continuations that sound like the chosen maqam, join the input and are not copies. Metrics follow
  that: distance of continuation statistics to the musicians' own continuations of the same prompts (14 statistics: motion, range,
  repetition, pitch-class fit…), maqam pitch-class fit and Bayati colour, copying, and teacher-forced pitch bits/note. Different errors
  matter differently: leaving the maqam or copying is worse than a dull but plausible line (rare-pitch and copy metrics reported
  separately). Pre-registered listening rule (≥ 3 raters incl. an expert; paired Wilcoxon on overall preference) in
  [v3_experiment.md](v3_experiment.md); temperature acceptance band defined before results ([temperature study](figures/temperature_study/REPORT.md)).
- **Missing for 5:** an observable acceptance condition from the workflow (e.g., "a musician keeps or edits at least one of four
  continuations in ≥ 50% of sessions") measured with users. We do not invent a threshold without user evidence.

## 3. Current alternative — provisional 3

- **Evidence:** the order-4 Kneser–Ney n-gram is the statistical comparator; all models run on the same 106 validation tasks, 3 seeds,
  identical decoding (T = 1, register guard), with paired performance-bootstrap CIs; teacher-forced on identical targets
  ([DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md), [FINAL_EVALUATION.md](FINAL_EVALUATION.md)). Fairness checks: n-gram order chosen
  by its own validation rule; the strongest n-gram variant we could build (pitch × interval) was added; prediction vs generation
  separated.
- **Honest limit:** the n-gram is *not* the musician's current practice. The human continuation of each prompt is used as the reference
  for what a musician actually played, but a musician's own continuation of *their* melody has not been compared with the tool.
- **Missing for 5:** implement/observe the current practice (e.g., a musician's own continuations of the same prompts, timed) and compare.

## 4. ML design decision — provisional 5

- **Order N:** orders 1–6, paired one-SE rule → N = 4 (re-derived), longer contexts add 2.7× entries without gain.
- **Representation:** pitch vs direction vs interval vs product on the common 374-event space; direction loses interval size (+0.152
  nats/note worse), interval gains in prediction but loses the maqam in generation (27% rare pitch classes); product restores it.
- **Model:** LSTM v1 vs v2 (longer training): better perplexity, no gain in generation (−0.001 [−0.031, +0.041]) → simplest adequate
  model (v1) kept as default. v3 ablations (time-stretch, tempo conditioning, modulation oversampling, scheduled sampling) in
  [v3_experiment.md](v3_experiment.md), [v3_scheduled_sampling.md](v3_scheduled_sampling.md).
- **Decoding:** temperature sweep → 1.0–1.1 acceptable; T = 1.0 kept.

## 5. Data and test validity — provisional 5

- **Evidence:** 179 performances split 139/20/20 by maqam × group × instrument cell with duplicates and related passages grouped
  (`configs/taqasim_v1/split_freeze.json`); 106 validation / 100 test tasks frozen with content hashes. Vocabulary, duration edges,
  pitch-class profiles, motion emissions and the vibrato profile are fitted on training only (code refuses other splits).
  **Direct audit** ([src/validity_audit.py](../src/validity_audit.py)): counts match documentation; 0 duplicate files; 0 of 164 groups
  span splits; held-out passages shared with training (max 28 intervals) ≤ the level between unrelated training performances (30);
  no artifact reports test use. **Point of use:** inference sees only the uploaded melody and user settings (tonic hint computed from
  the upload); reference continuations are used only for evaluation.

## 6. Measured user outcome — provisional 3

- **Evidence:** on 106 held-out validation tasks (20 performances, 318 continuations per model): LSTM v1 vs n-gram distance to human
  0.162 vs 0.478, difference −0.316 [−0.383, −0.234]; Bayati colour 6.0% vs human 13.8%; copying below human level.
- **Distinctions:** predictive performance (bits/note), musical-quality proxies (distance, colour, copying) and **actual usefulness to
  users (not measured)** are reported separately.
- **Confirmatory test run (once, after approval):** LSTM v1 − n-gram −0.260 [−0.340, −0.161] on 100 test tasks; same ranking as validation.
- **Expert review:** Prof. Joseph Bakarji reviewed and confirmed the output; he noted a bigger dataset would allow improvements
  ([EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md)). Informal and unblinded, so it complements but does not replace the listening study.
- **Missing for 5:** an observed user-level acceptance condition and blinded listener ratings (packages ready).

## 7. Failure analysis — provisional 5

- **Failure:** Bayati's characteristic colour fades in free generation (human 12.6–15.7% per 8-event window vs v3 8.5% → 3.7%; LSTM v1
  ~5–6%); register drift and loops at low temperature; wrong maqam labels undetected.
- **Causes / mitigations tested:** teacher-forced v3 predicts the colour at 7.1% vs 8.1% actual → exposure bias, not missing knowledge;
  modulation oversampling (failed pre-registered check), scheduled sampling vs matched control (pitch −0.022 bits/note but colour still
  fades; verdict not supported), pitch × interval product (+3.1 pp colour vs pitch n-gram, still below human), temperature (low T →
  loops 3.3–9.6 vs human 2.9).
- **Remaining rate and human action:** colour remains at ~half the human rate for every model; users should reject or edit
  continuations that leave the maqam, lose its colour, loop, or drift after ~32 events ([RESPONSIBLE_ML.md](RESPONSIBLE_ML.md)).

## 8. Approved constraint (limited maqam-labelled data) — provisional 5

- **Evidence:** nested, leakage-group-aware subsets (25/50/75/100%), n-grams × 5 draws and LSTM × 2 runs, validation fixed
  ([DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md)). Pitch n-gram degrades most (2.65 ± 0.08 → 2.14 pitch bits/note from 25% to 100%);
  pitch × interval on 25% (2.12 ± 0.04) matches the pitch n-gram on 100%; rare-note prediction is where scarcity hurts most. Operating limits
  stated in the study. LSTM (v1 architecture, 2 runs): 2.41 → 1.93 pitch bits/note,
  yet its generations stay closest to human at every fraction (0.19–0.27 vs ≥ 0.47 for n-grams).

## 9. Responsible ML — provisional 5

Three topics with project evidence (cultural representation; copyright/licensing/memorization; human control and misleading output).
Most consequential risk (wrong maqam presented as authoritative) audited on 106 prompts × 2 labels; candidate detector tested and
rejected (74.5% accuracy, 14–33% false alarms); residual risk and affected users documented ([RESPONSIBLE_ML.md](RESPONSIBLE_ML.md)).

## 10. Working application — provisional 3 (5 open for the reviewer)

Complete workflow (upload → validation → tonic hint → generation with 6 models → piano roll → playback, tuning/vibrato A/B → MIDI/WAV)
verified by 12 browser tests against the real backend and 54 API cases. The fresh representative task with expected result is in
[REVIEWER_GUIDE.md §2](REVIEWER_GUIDE.md); it needs the private checkpoints (access route §5), so the 5-point check stays open.

## 11. End-to-end reliability — provisional 5

Ordinary (28), difficult (12), invalid (13) and operational cases, repeated use (20 identical requests → identical output, stable
latency), missing artifacts → health OK, generation disabled with blockers, 503, UI disables generation; lossy steps disclosed
([RELIABILITY_TEST_REPORT.md](RELIABILITY_TEST_REPORT.md)). Not implemented: server-side timeout (bounded workload instead).

## 12. Recommendation and depth — provisional 5

- **Recommendation:** use MAQAM AI as an idea generator for Rast/Bayati sketches of 16–32 events, LSTM v1, T = 1.0 with the register
  guard, 12-tone playback by default; listen to several threads; keep the human decision. Do not use it as a reference for maqam
  intonation or authentic performance, for other maqams, for polyphonic input, or beyond ~32 events without editing; retain the current
  method (teacher, recordings, own improvisation) for learning a maqam's practice.
- **Decision traced (n-gram representation):** professor's feedback → direction n-gram (prediction worse) → interval n-gram (prediction
  better) → generation check reveals maqam loss (27% rare pitch classes) → product mitigation restores it → still behind LSTM v1 in
  generation → added as a labelled baseline, default unchanged.
- **Second trace (temperature):** professor's feedback → jump histograms over 11 temperatures → acceptable band 1.0–1.1 → default kept at 1.0.

## 13. Independent reproduction — provisional 3 (5 open)

Commands for every result, frozen manifests and hashes ([REVIEWER_ARTIFACT_MANIFEST.json](REVIEWER_ARTIFACT_MANIFEST.json),
`python -m src.verify_setup`), records with seeds and git commit. An internal re-run of the main comparison from a clean commit (53f5e7e) into a new folder reproduced every
number exactly (distances, paired differences, teacher-forced bits; identical input hashes), see [FINAL_PROJECT_STATUS.md](FINAL_PROJECT_STATUS.md). The independent re-run by a reviewer needs the private checkpoints or
retraining (checkpoints stay private because the dataset has no licence for redistribution, although the author approved our use), so the 5-point check stays open.
