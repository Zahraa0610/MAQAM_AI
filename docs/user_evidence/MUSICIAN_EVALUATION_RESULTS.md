# MAQAM AI — Final evaluation evidence and preliminary musician study

**EECE 490 | American University of Beirut | Evidence snapshot: December 3, 2026**

**Status:** preliminary musician evaluation completed (two respondents); independent evaluation of Experimental LSTM V3 and a larger listening study remain open. This document supplements, not replaces, the existing quantitative evaluation reports. No frozen-test run or model training was performed to prepare this document.

## 1. Executive summary

MAQAM AI is a symbolic Arabic melodic co-composition assistant for Rast and Bayati. Its goal is to produce musically coherent suggestions that a musician can keep, edit or reject. Our final application offers Experimental LSTM V3 (`v3_stretch_moderate_s42`) as its default and the pitch × interval n-gram as its statistical baseline. LSTM V1 remains the tested fallback.

Three complementary types of evidence support the project:

1. **Frozen quantitative test:** LSTM V1 reduced distance to human musical statistics by 64.0% compared with the original pitch n-gram. Longer training in V2 improved prediction, but did not establish better free generation.
2. **Experimental V3 validation:** lower pitch prediction loss, closer rhythmic statistics, more human-like detached-note frequency and improved tempo following supported the final product selection. V3 was not included in the frozen test.
3. **Preliminary musician evaluation:** both respondents found generated continuations usable with minor editing (2/2). Maqam authenticity received the highest mean score among the four fully visible listening criteria (4.92/5, pooled across anonymous samples). Both respondents described maqam preservation as a strength. Rhythm, sudden jumps and maqam coverage remain improvement opportunities.

Professor Joseph Bakarji's qualitative consultation, reported separately, supports the model's potential and the importance of collecting more diverse training performances.

**Recommendation:** use Experimental V3 for short, musician-supervised Rast and Bayati continuations. Retain the hybrid n-gram for comparison and V1 as a fallback. Do not represent the small survey as conclusive proof of model superiority or population-level usefulness.

## 2. Evaluation objectives and success conditions

| Objective | Evidence | Interpretation |
|---|---|---|
| Learn next musical events | Pitch bits/note and joint-token loss | Predictive ability under real context |
| Generate coherent continuations | Free-generation distance to human statistics, rhythm, jumps, repetition | Musical-statistics proxies, not subjective quality |
| Respect selected maqam | Listener authenticity ratings, qualitative comments and symbolic pitch audits | Perceived maqam preservation; not automatic maqam identification accuracy |
| Provide useful ideas | At least one generated suggestion worth keeping or editing | Proposed user-facing success condition from presentation slide 2 |
| Operate reliably | API and browser tests, local CPU latency | Technical viability under documented conditions |
| Understand data scarcity | Learning curves across training fractions | Evidence for approved real-world constraint |

For the practical usefulness question, count “usable without editing” and “usable with minor editing” as meeting the keep/edit condition. In this survey, both responses are unambiguously in the latter category. This is a self-reported usefulness outcome; actual acceptance, export, time savings and an observed editing workflow have not been established by these screenshots. No numerical target for a population acceptance rate is claimed to have been preregistered.

## 3. Data and quantitative evaluation validity

The Taqāsīm MIDI corpus contained 718 source files; 179 Rast and Bayati performances were retained (90 Rast, 89 Bayati). The original split is 139 training, 20 validation and 20 test performances. Related-passage groups were kept within splits (164 groups, zero crossing), and preprocessing statistics and vocabulary were fitted using training data only. V3 retains the split identities but excludes three conflicting-tonic training files. Overlapping windows are not independent performances.

The original frozen test was run once on December 1: 100 continuation tasks from 20 unseen performances, three generation seeds (42–44), 32-event prompts and 32-event continuations, temperature 1.0, top-p 1.0 and register guard ±12 semitones. The approved manifest and results are retained unchanged. Experimental V3 was selected later using validation and preliminary team listening; it is not a frozen-test candidate.

### 3.1 Frozen test: four original candidates only

| Model | Pitch loss (bits/note ↓) | Free-generation distance (↓) |
|---|---:|---:|
| Original pitch n-gram | 2.245 | 0.406 |
| Pitch × interval n-gram | 1.955 | 0.301 |
| LSTM V1 | 2.006 | 0.146 |
| LSTM V2 | 1.942 | 0.149 |

Pitch loss is mean negative log2 probability of the true next pitch (duration marginalized where needed). Free-generation distance is the mean standardized gap across 14 musical statistics against human continuations, aggregated at performance level. Lower is better for both metrics. The distance is not a direct measure of beauty or creativity.

- V1 vs original n-gram: (0.406 − 0.146) / 0.406 = 64.0% lower statistical distance; paired difference −0.260, 95% CI [−0.340, −0.161].
- V1 vs hybrid n-gram: paired difference −0.155, 95% CI [−0.219, −0.059].
- V2 vs V1: +0.003, 95% CI [−0.038, +0.041]; inconclusive.

The confidence intervals use paired performance-level bootstrap, not individual overlapping notes. The test supports a generation advantage for the original LSTM over both n-grams, not for every neural model or every musical measure.

### 3.2 Experimental V3: validation only

| Metric | V1 | V2 | Experimental V3 | Human reference |
|---|---:|---:|---:|---:|
| Pitch loss (bits/note) | 1.942 | 1.871 | 1.766 | — |
| Rhythm distance | 1.442 | — | 0.884 | Reference |
| Detached note transitions | 3.2% | — | 22.6% | 25.8% |
| Prompt–continuation pace correlation, slowed prompts | 0.01 | — | 0.37 | 0.52 |
| Bayati colour share, 64-event continuations | — | — | 6.0% | 15.1% |

The validation study used 106 prompts, three seeds and 64-event continuations, with normal and slowed inputs. Pitch loss decreased by 9.1% relative to V1 and rhythm distance by 38.7%. The paired rhythm-distance difference (V1 − V3) is +0.558 [0.435, 0.655]. The overall pitch-statistics distance difference was inconclusive (+0.094 [−0.022, +0.217]).

V3's factorized representation uses 87 token categories rather than 374, 16 duration bins with legato/detached articulation, tempo conditioning and time-stretch augmentation. The model has more parameters and more token steps per note, not fewer. Native per-token losses are not comparable across these representations; pitch bits/note on the same notes is appropriate.

Combining V3 with other models improved prediction but did not justify adoption for free generation; scheduled sampling, oversampling and reranking did not meet their predefined improvement criteria. The selected standalone V3 remains experimental. Validation was used for model selection, so these are not independent test results.

## 4. Preliminary musician evaluation: methodology

### 4.1 Participants and materials

- Two respondents reported musical experience: one oud player and one qanun player with nine years of experience. No names are included.
- The submitted Google Forms screenshots show one Rast prompt and one Bayati prompt, each with three anonymous samples (A, B, C).
- Four rating criteria are fully visible for every sample: melodic coherence, maqam authenticity, continuity with the input melody and rhythmic naturalness, using an integer 1–5 scale (higher is better).
- The form also asked overall sample preference, practical usefulness, strengths, limitations, improvements and attribution consent.
- The intended project listening package used validation prompts and shuffled human/LSTM/n-gram continuations. The exact audio files presented, per-prompt answer key, playback settings, listening supervision and degree of blinding have not been verified against the survey screenshots. Therefore, this report preserves anonymous labels and does not assert that the planned protocol was followed in full.
- The full planned four-prompt, at-least-three-rater study is not established as completed. This report covers the two prompts shown, not the entire planned package.

### 4.2 Source and calculation procedure

Source: 11 Google Forms summary screenshots supplied by the team, timestamped December 3, 2026 at approximately 13:39 local time (filenames `WhatsApp Image 2026-12-03 at 1.39.39 PM*.jpeg`, `1.39.40 PM.jpeg`, `1.39.43 PM*.jpeg`). The visible legend maps scores 1–5 to blue/red/orange/green/purple, respectively. Counts were transcribed from the visible bars, not inferred from respondent identities. The two individual response records, raw Forms export and full hidden-right columns were not supplied.

For each sample/criterion, mean = sum(score × count) / sum(count). Pooled means combine the six sample means equally, equivalently 12 ratings per criterion because each sample has two ratings. The independent participant count is **n = 2**, not 12, 48 or the number of model-generated events. The counts cannot recover respondent-level associations. Do not reconstruct individual records from aggregate charts.

The accompanying `listening_rating_counts.csv`, `preference_counts.csv` and `usefulness_counts.csv` provide the visible counts in machine-readable form. `verify_survey.py` checks counts and recomputes the results with standard Python only. These files are derived evidence; retain original screenshots and consent records privately, and reconcile against the complete Forms CSV if available.

## 5. Listening results

### 5.1 Sample-level means (out of 5)

| Maqam | Anonymous sample | Coherence | Authenticity | Continuity | Rhythm |
|---|---|---:|---:|---:|---:|
| Rast | A | 4.0 | 5.0 | 4.0 | 3.5 |
| Rast | B | 4.0 | 5.0 | 4.5 | 4.0 |
| Rast | C | 4.0 | 5.0 | 4.5 | 4.0 |
| Bayati | A | 4.0 | 4.5 | 3.5 | 3.5 |
| Bayati | B | 4.5 | 5.0 | 4.5 | 4.0 |
| Bayati | C | 4.5 | 5.0 | 4.0 | 5.0 |

### 5.2 Pooled ratings across anonymous samples

| Criterion | Score sum | Ratings | Mean /5 | Ratings 4 or 5 |
|---|---:|---:|---:|---:|
| Maqam authenticity | 59 | 12 | **4.92** | 12/12 |
| Melodic coherence | 50 | 12 | **4.17** | 12/12 |
| Continuity with input | 50 | 12 | **4.17** | 11/12 |
| Rhythmic naturalness | 48 | 12 | **4.00** | 9/12 |

Maqam authenticity was the highest-rated visible dimension. Eleven of twelve authenticity ratings were 5/5 and one was 4/5. Rhythm was the lowest-rated visible dimension, consistent with the reported rhythm limitation. These are descriptive ratings of the listening set, which may include a human reference. They are not V3-specific scores.

The articulation/expressiveness and overall musical quality columns are not fully visible; their values are not reported. The form's overall preference question is separate from an overall quality rating. No microtonality/vibrato A/B results are available in the supplied screenshots.

### 5.3 Overall preference

| Maqam | A | B | C | No clear preference | Votes |
|---|---:|---:|---:|---:|---:|
| Rast | 0 | 1 | 1 | 0 | 2 |
| Bayati | 0 | 0 | 2 | 0 | 2 |

Rast preference was split between B and C; both Bayati votes favored C. A/B/C must be decoded independently for each prompt using the answer key for the exact distributed files. C cannot be assumed to be the same model across prompts. No model-specific preference rate, human-vs-AI discrimination or superiority claim is supported until that mapping is verified. With n = 2, report descriptive results, not significance tests or population-level conclusions.

## 6. Practical application outcome

Question: “Were any generated continuations useful?”

| Answer | Count |
|---|---:|
| Yes — usable without editing | 0 |
| Yes — usable with minor editing | **2** |
| Potentially — substantial editing needed | 0 |
| No — none were useful | 0 |
| Total | 2 |

**Observed survey response: 2/2 respondents reported a useful continuation with minor editing.** This is preliminary support for the original user-facing keep/edit success condition. It does not establish that either respondent exported a file, completed an editing task, saved time versus their usual workflow, or would use the system regularly. The model used for each respondent's live generation is not confirmed in these screenshots; the configured product default is Experimental V3, not evidence of individual use.

## 7. Qualitative feedback and product decisions

Both participants highlighted maqam preservation. Anonymous comments, reproduced as submitted (with original wording):

- “Generated notes stick to Maqam and can be edited / used directly”
- “Staying in the maqam”

One respondent answered the limitations question: “Unnatural rhythm”. The other did not provide a visible response to that question; do not interpret silence as no limitation.

Both answered the improvement question:

- “Expanding to different Maqams for wider use”
- “Sudden Jumps”

| Finding | Product implication | Status |
|---|---|---|
| Perceived maqam preservation | Retain maqam conditioning; distinguish preservation from detection | Supported by small survey |
| Useful material with minor editing | Keep MIDI export and musician decision-making central | Supported by self-report |
| Unnatural rhythm | Continue evaluating rhythmic phrasing even after V3 improvements | Open |
| Sudden jumps | Investigate interval outliers and context-aware generation safeguards | Open |
| More maqams requested | Expand only when reliable labelled data and evaluation are available | Future work |

A survey of perceived maqam authenticity does not measure automatic maqam or tonic classification accuracy, long-horizon modulation retention, exact intonation, or the proportion of all generated notes in a scale. A newer detection implementation, if present, requires its own labeled evaluation. The previously documented Bayati colour and wrong-label limitations should not be removed without supporting evidence.

## 8. Expert consultation and data scarcity

Professor Joseph Bakarji, musician and AI instructor, provided a qualitative, unblinded review of generated outputs. The team reports that he agreed the model is strong and identified a larger training dataset as a promising improvement. This is a paraphrase of team-reported feedback, not a direct quote, formal certification or independent benchmark validation.

The consultation took place on November 12, 2026, as confirmed by the team on December 3, 2026 and recorded in `docs/EXPERT_FEEDBACK.md`; references to November 26 (e.g., Appendix N and speaker notes) should be corrected to November 12. According to the git history, the models that existed on November 12 were the original pitch n-gram and LSTM V1 (V2 and the studio were added on November 22, V3 on November 23), so the consultation predates V3, the hybrid n-gram and vibrato. The team also reports a positive assessment; no new dated, signed rating record or individual survey response from Bakarji was supplied with the screenshots. Keep expert consultation separate from the two respondents, unless membership is verified. Do not claim that he approved the tuning, final checkpoint or all evaluation results specifically.

The approved real-world constraint is scarcity of reliable maqam-labelled performances. The earlier learning-curve study retrained the statistical models and V1 architecture on nested 25%, 50%, 75% and 100% training fractions, with validation fixed. All reported curves improved over the tested fractions. The hybrid n-gram at 25% achieved 2.122 pitch bits/note versus 2.144 for the original pitch n-gram at 100%, supporting the value of better representation under limited data. V3 was not part of that study. Fixed epochs give smaller LSTM subsets fewer optimization updates, and only two LSTM repeats were used per fraction; do not extrapolate a guaranteed benefit outside the tested range.

Retain the complete data-efficiency study and learning curves in `docs/DATA_EFFICIENCY_STUDY.md` and presentation Appendix F even when slide 14 is replaced with musician results.

## 9. Reliability, safety and deployment evidence

The current presentation documents the December 2 local reliability rerun: 54/54 API cases behaved as expected, 37/37 backend unit tests, 36/36 frontend tests plus a clean build, 12/12 browser tests, and 106 targeted research tests passed with one skipped. Median local CPU request latency for V3 was 133 ms for one 32-event continuation and 724 ms for four 64-event continuations. These are reported local measurements, not a new run or hosted latency. The full research suite has known caveats; consult the original report rather than claiming every test passed.

Optional tuning and vibrato are experimental rendering layers; the LSTM does not learn exact microtonal intonation from this MIDI. The prior copying audit did not include V3. Users retain control over the result. Dataset academic-use permission is documented, but public redistribution rights are not established. Do not commit private recordings, checkpoints, unredacted respondent data or keys that compromise ongoing blinded evaluation.

## 10. Rubric evidence crosswalk

The following uses the application criteria as transcribed in Appendix A of the current presentation. It is an evidence index; it assigns no scores. The original grading PDF was not available for direct inspection when preparing this report.

| Criterion | Evidence to inspect | Remaining gap / limitation |
|---|---|---|
| A1 User and problem | Survey musician backgrounds; slides 2–3; §§4, 6–7 | No real creative-block interview or independently observed normal workflow in supplied screenshots |
| A2 Definition of success | Slide 2 keep/edit condition; §§2, 6; usefulness counts | 2/2 self-reported success; no pre-set population threshold or larger validation |
| A3 Current alternative | Frozen matched n-gram comparison; `FINAL_EVALUATION.md`; §3 | Human composition workflow not measured |
| A4 ML design decision | `FINAL_MODEL_SELECTION_STUDY.md`, `DIRECTION_NGRAM_STUDY.md`; §3 | V3 selection relies on validation |
| A5 Data and test validity | `FINAL_EVALUATION.md`, frozen manifest, grouped split; §3 | V3 lacks fresh independent test |
| A6 Measured user outcome | §§5–7; counts CSVs and verifier | Direct user feedback now available, but n=2; exact model mapping and actual workflow observation missing |
| A7 Failure analysis | `FINAL_MODEL_SELECTION_STUDY.md`, `v3_scheduled_sampling.md`; §7 | New user feedback not yet translated into tested fixes |
| A8 Approved constraint | `DATA_EFFICIENCY_STUDY.md`, expert feedback; §8 | Dataset diversity remains limited |
| A9 Responsible ML | `RESPONSIBLE_ML.md`; §§9, 11 | V3 copying audit and exact intonation validation remain open |
| A10 Working application | Studio, `REVIEWER_GUIDE.md`; §6 | Independent fresh reviewer task still needed |
| A11 End-to-end reliability | `RELIABILITY_TEST_REPORT.md`; §9 | Hosted run not benchmarked |
| A12 Recommendation and depth | `FINAL_MODEL_SELECTION_STUDY.md`, survey and expert input; §§1, 7–8 | Larger controlled listening study and verified model preferences |
| A13 Independent reproduction | `REVIEWER_GUIDE.md`, artifact manifest, survey verifier | Independent instructor rerun and authorized access to artifacts remain pending |

The new survey is most directly relevant to A2 and A6, and adds qualitative evidence for A1, A7 and A12. It does not replace evidence of a measured human workflow, complete protocol, or independent reproduction.

## 11. Consent, limitations and next steps

The consent summary shows one respondent allowing attributed quotation and one allowing anonymous quotation. Because the screenshots cannot link consent to individual comments, use anonymous quotes for both. Do not publish the response-level export, identifying metadata, timestamps linked to individual people or private audio without checking consent and dataset-use permissions. Retain private source evidence for instructor inspection if authorized.

Main limitations: two respondents; two prompts; unknown exact audio/sample mapping and unverified presentation conditions; partial rating columns; no verified completion times, observed workflow comparison or tuning A/B responses; no independent V3 test. The musician ratings support feasibility and perceived usefulness, not a universal claim of authenticity or superiority. The original planned study required at least three raters including an Arabic-music expert; the available evidence does not establish that criterion has been reached.

**Recommended before submission, if actual evidence is available:**

1. Export the complete Google Forms responses CSV, keep it private, verify the aggregate counts and add the two missing rating criteria if present.
2. Verify the answer key and exact distributed files for each prompt; then calculate per-model descriptive ratings and votes without exposing the key during ongoing listening.
3. Obtain a third independent musician rating using the same protocol and record the expert's dated feedback with permission; do not invent missing observations.
4. Observe a musician's actual workflow: task, ordinary alternative, time to usable idea, accepted/edited/rejected result. Record measured outcomes rather than assumed savings.
5. Let an independent reviewer run a fresh team-authored input and the documented validation reproduction commands. Do not rerun or modify the frozen test for model selection.
6. Update the presentation, README, expert feedback, rubric audit and evidence index consistently. Keep historical results unchanged.

## 12. Reproduction and provenance

From repository root, run:

```bash
python docs/user_evidence/verify_survey.py
```

This recomputes the screenshot-derived counts and summary statistics. It does not authenticate the original Forms responses or re-evaluate models.

For model evaluation and reviewer access, follow `docs/REVIEWER_GUIDE.md` and `docs/REVIEWER_ARTIFACT_MANIFEST.json`. Existing reports referenced here are the project's reported results, not rerun by the author of this supplemental evidence package. Source of technical values: supplied 36-slide `EECE 490 Final Presentation.pptx`, especially slides 5, 11–16, Appendix A, F, I, J, N, O and Q. Relevant repository paths:

- `docs/FINAL_EVALUATION.md` and `configs/final_evaluation/manifest_v1.json` — frozen quantitative benchmark.
- `docs/FINAL_MODEL_SELECTION_STUDY.md` — V3 validation and selection.
- `docs/DATA_EFFICIENCY_STUDY.md` — constraint investigation.
- `docs/EXPERT_FEEDBACK.md` — consultation and permission.
- `docs/RELIABILITY_TEST_REPORT.md` — local reliability.
- `docs/RESPONSIBLE_ML.md` — known risks.
- `docs/RUBRIC_EVIDENCE_MAP.md`, `docs/EVIDENCE_INDEX.md`, `docs/REVIEWER_GUIDE.md` — submission crosswalk and reproduction.

## 13. Presentation-ready conclusion

Our original frozen evaluation established that LSTM V1 generates continuations statistically closer to human performances than our n-gram baselines. Experimental V3 subsequently improved pitch prediction and rhythmic representation on validation, and was chosen as the product default. In a preliminary survey with two musicians, both reported that generated continuations were useful with minor editing. Across anonymous listening samples, maqam authenticity was the highest-rated visible aspect (4.92/5). Professor Joseph Bakarji's qualitative feedback supports the model's potential and the importance of more diverse training data. The remaining priorities are natural rhythm, melodic jumps, additional maqams and a larger, controlled user evaluation. These findings support MAQAM AI as a creative assistant, with the musician making the final decision.
