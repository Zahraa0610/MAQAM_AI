# Final project status (2026-12-01)

> **Final submission (2026-12-04).** The presentation was delivered on 4 December. The repository is the complete submission:
> - slides (.pptx with speaker notes, and .pdf): [presentation/](presentation/);
> - demonstration video: [demonstration/](demonstration/README.md);
> - proposal and poster: [project_materials/](project_materials/);
> - limitations and future directions: [LIMITATIONS.md](LIMITATIONS.md);
> - how maqam consistency is achieved: [MAQAM_CONSISTENCY.md](MAQAM_CONSISTENCY.md);
> - research index: [RESEARCH_INDEX.md](RESEARCH_INDEX.md);
> - reproduction and checkpoint access: [REPRODUCIBILITY.md](REPRODUCIBILITY.md);
> - equal (50/50) contributions: [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
>
> Still open: an independent rerun (needs checkpoint access), a model-mapped and larger listening study, a V3 copying audit, and a
> benchmark of the hosted service's latency. Earlier status text below is kept as written.

> **Update 2026-12-02: final product decision.** The studio now shows two models: **MAQAM AI — LSTM** (LSTM v3 `v3_stretch_moderate_s42`, default) and **N-gram — Statistical baseline** (pitch × interval). LSTM v1, v2, `v3_main` and the pitch n-gram are hidden but still served by id; v1 is the internal fallback. v3 was **not** a candidate in the frozen final test benchmark, which remains a valid comparison of LSTM v1, v2 and the n-grams only. Evidence (validation only), limitations and the Bakarji listening package: [FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md). The text below is kept as written on 2026-12-01.

**Verification on 2026-12-02 (final configuration, Windows laptop, CPU only):** backend 37/37; research subset 106 pass (1 skipped);
frontend 36/36 + build; browser 12/12; `src.reliability_check` 54/54 with the v3 default; CPU latency ≤ 0.72 s for 64 events × 4
continuations; `src.verify_setup` all artifacts present (rebuilt n-gram `.gz` files differ only by gzip timestamp). Evidence map:
[EVIDENCE_INDEX.md](EVIDENCE_INDEX.md); rubric evidence map: [RUBRIC_EVIDENCE_MAP.md](RUBRIC_EVIDENCE_MAP.md).

**Update 2026-12-03:** preliminary musician survey added ([MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md)): two musicians, 2/2
usable with minor editing, maqam authenticity 4.92/5, rhythm 4.00/5 (lowest); samples not yet mapped to models. Live demo:
<https://maqam-ai-d5qf.onrender.com/#/studio>.

**Remaining before submission (updated 2026-12-03):** map the survey's A/B/C samples to models with the answer key, if available;
record any further Bakarji feedback in [EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md); one user interview (rubric criterion 1); optional direct validation comparison of
v3 vs the pitch × interval n-gram; private checkpoint access for the instructor; commit and push the final branch; submit the GitHub URL
by midnight on 4 December. Items in §4–§5 below that name LSTM v1 as the default are superseded by the update above.


Merged into `main` (PR #5). Everything below was run on validation data, except the single confirmatory test evaluation (§2). Details: [master report](MAQAM_AI_MASTER_REPORT.md).

## 1. Implemented in this round

| Area | What | Files |
|---|---|---|
| Direction / interval n-grams | direction (UP/DOWN/SAME), signed-interval and pitch × interval product n-grams on the common 374-event space; order selection; generation comparison | `src/motion_ngram.py`, `src/motion_study.py`, `tests/test_motion_ngram.py`, [DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md) |
| New studio model | "n-gram: pitch × interval (new baseline)" (`kind: motion_product`), status check, backend test | `src/inference.py`, `app/backend/service.py`, `app/backend/inference_config.json`, `app/backend/tests/test_api.py` |
| Data efficiency | nested leakage-group subsets; n-gram × 5 draws, LSTM × 2 runs per fraction | `src/data_efficiency.py`, [DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md) |
| Pitch bends | survey of the source bends; training-only vibrato profile; validation check; four conditions | `src/pitchbend_study.py`, `src/expression.py`, [EXPRESSIVE_PITCH_BEND_STUDY.md](EXPRESSIVE_PITCH_BEND_STUDY.md) |
| Vibrato in the studio | API `expression` field (MIDI with vibrato, with and without tuning), synth detune automation, independent toggle, A/B, downloads | `src/microtonal/render.py` (`bend_events`, `verify_trajectories`), `app/backend/schemas.py`, `app/frontend/src/{api,audio,tuning,App}.ts(x)`, tests incl. a browser test |
| Listening material | blinded four-condition package (2 melodies × 4 renderings) with private key | `src/expression_listening.py` → `dist/MAQAM_AI_expression_listening/` |
| Audits | data validity/leakage, memorization, maqam-label risk | `src/validity_audit.py`, `src/memorization_audit.py`, `src/maqam_check_audit.py`, [RESPONSIBLE_ML.md](RESPONSIBLE_ML.md) |
| Reliability | 54 end-to-end API cases + CPU latency | `src/reliability_check.py`, [RELIABILITY_TEST_REPORT.md](RELIABILITY_TEST_REPORT.md) |
| Final evaluation | frozen manifest, test-split guard, provenance hashes, validation dry run | `src/final_evaluation.py`, `configs/final_evaluation/manifest_v1.json`, `tests/test_final_evaluation.py`, [FINAL_EVALUATION.md](FINAL_EVALUATION.md) |
| Reviewer setup | artifact manifest with SHA-256, setup checker, reviewer guide, example melodies | `src/verify_setup.py`, `docs/REVIEWER_ARTIFACT_MANIFEST.json`, [REVIEWER_GUIDE.md](REVIEWER_GUIDE.md), `docs/examples/` |
| Rubric evidence and presentation | rubric evidence map; presentation preparation guide (archived after the talk) | [RUBRIC_EVIDENCE_MAP.md](RUBRIC_EVIDENCE_MAP.md), [archive/PRESENTATION_GUIDE.md](archive/PRESENTATION_GUIDE.md) |
| Earlier (29 Nov) | temperature study | `src/temperature_study.py`, [figures/temperature_study/REPORT.md](figures/temperature_study/REPORT.md) |

Oud sound was out of scope and not touched.

## 2. Main results (validation)

- **N = 4** re-derived (paired one-SE rule); direction-only n-grams predict pitch worse (+0.152 nats/note), interval n-grams better but
  drift out of the maqam in generation (27% rare pitch classes); the pitch × interval product predicts pitch better than LSTM v1
  (−0.076 nats/note) but generates further from human continuations (0.349 vs 0.162).
- **Test set (run once after approval):** LSTM v1 − n-gram −0.260 [−0.340, −0.161]; same model ranking as validation ([FINAL_EVALUATION.md §5](FINAL_EVALUATION.md)).
- **LSTM v1 stays the default:** closest to human continuations, −0.316 [−0.383, −0.234] vs the n-gram baseline; LSTM v2 no better
  (−0.001 [−0.031, +0.041]).
- **Scarce data:** see [DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md).
- **Pitch bends:** ornaments, not microtones; data-derived vibrato matches held-out ornament rates better than none or indiscriminate
  vibrato (rate error 0.057 vs 0.077 vs 0.354).
- **Temperature:** 1.0–1.1 within human jump variation; low T loops.
- **Expert review:** Prof. Joseph Bakarji confirmed the output; bigger data would help ([EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md)).
- **Risks:** no leakage; models copy less than human continuations; a wrong maqam label is practically never flagged (residual risk).

## 3. Verification run on 2026-12-01

| Suite | Result |
|---|---|
| Research `python -m unittest discover -s tests` | 224 tests: all pass except the 2 known AMICOR tests that need optional Notebook 01 raw data (1 skipped) |
| Backend `python -B -m unittest discover -s app/backend/tests` | 29 / 29 |
| Frontend `npm test` / `npm run build` | 36 / 36, build OK |
| Browser `npm run test:browser` | 12 / 12 |
| `python -m src.reliability_check` | 54 / 54 |
| `python -m src.verify_setup` | all 18 artifacts present and matching |
| Reproduction: `python -m src.final_evaluation --split validation --output models/final_evaluation_v1/internal_rerun` from clean commit 53f5e7e | **identical** to the dry run (every distance, paired difference and teacher-forced number; same input hashes) |

Compute: all studies on a laptop CPU; the slowest were the 8 data-efficiency LSTM trainings (≈ 2.5 h wall with 4 in parallel). The
final-evaluation dry run takes about 10 minutes.

**Known issues / not done:** no server-side request timeout; glides omitted (no consistent pattern in the data); v3 not part of the
final evaluation; the data-efficiency LSTM runs all reached the 16-epoch cap (same budget as LSTM v1).

## 4. Recommendation

- **Default:** LSTM v1, T = 1.0, register guard ±12 ("balanced"), 16–32 events, 3–4 threads; listen and edit.
- **Tuning / vibrato:** keep off by default; offer both as labelled experiments until listeners or an expert approve them.
- **Useful for:** sketching Rast/Bayati continuations from a monophonic phrase; exploring alternatives quickly (< 0.5 s on CPU).
- **Unreliable for:** other maqams; polyphonic input; exact intonation or ornament practice; Bayati modulation colour; continuations far
  beyond 32 events; any melody whose maqam label is uncertain.

## 5. Remaining actions for the team (external)

- [x] Review and merge `aya/final-submission` (PR #5).
- [x] Manifest approved by both; test evaluation run once and reported ([FINAL_EVALUATION.md §5](FINAL_EVALUATION.md)).
- [x] Merge `aya/approve-final-evaluation` (manifest approval + test results).
- [ ] Send `dist/MAQAM_AI_listening_test_round2.zip` and `dist/MAQAM_AI_expression_listening/` to ≥ 3 listeners incl. an Arabic-music
      expert; analyse with `src.v3.listening_analysis` (and a Friedman/Wilcoxon test for the expression ratings).
- [ ] Interview or observe one composer/student with the guide in [RUBRIC_EVIDENCE_MAP.md §1](RUBRIC_EVIDENCE_MAP.md).
- [x] Dataset use approved: the author recommended the Taqāsīm dataset for this project (email, 28 Oct 2026; [RESPONSIBLE_ML.md §B](RESPONSIBLE_ML.md)). Still to do: arrange private checkpoint access for the instructor.
- [ ] Rebuild the two new artifacts on Zahraa's machine (`src.motion_study select`, `src.pitchbend_study`) or add them to the team ZIP.
- [x] Presentation delivered on 4 December ([presentation/](presentation/)); demo video recorded ([demonstration/](demonstration/README.md)).
- [x] Final submission pushed to GitHub `main` on 4 December (tag `eece490-final-submission`).
