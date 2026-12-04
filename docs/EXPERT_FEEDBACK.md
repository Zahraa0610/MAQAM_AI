# Expert feedback on generated outputs

## Prof. Joseph Bakarji (course instructor; integration of AI with music), review on 2026-11-12

- **What happened:** Prof. Bakarji reviewed MAQAM AI's generated output and **confirmed the output** (as reported by the team).
- **Comment:** improvements could be made if the **dataset were bigger**.
- **Earlier feedback from him** that shaped this round: pitch bends make melodies sound more Arabic
  ([EXPRESSIVE_PITCH_BEND_STUDY.md](EXPRESSIVE_PITCH_BEND_STUDY.md)); try n-grams on melodic direction and justify N
  ([DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md)); quantify jumps per temperature ([temperature study](figures/temperature_study/REPORT.md)).
- **Date of the review:** 12 November 2026 (recorded in this file on 1 December 2026; date corrected from 26 November on 3 December 2026).
- **What he heard:** generated continuations from the models that existed at the time. According to the git history, on
  12 November 2026 these were the pitch n-gram and LSTM v1; the studio app and LSTM v2 were added on 22 November, the LSTM v3
  checkpoints on 23 November, and the pitch × interval n-gram and vibrato layer on 1 December. **His review therefore predates the
  final product model (v3).**
- **Further remarks:** none recorded beyond the dataset-size comment.

## Dr. Fadi Al-Ghawanmeh (author of the Taqāsīm and AMICOR datasets), email to Zahraa Jouny, 28 October 2026

Recorded on 2 December 2026 from the email itself.
- **Dataset choice:** AMICOR was built for automated *tarjama* of mawwāl (an instrumental recapitulation of a vocal phrase); its oud
  phrases "will not necessarily lead anywhere from a structural perspective". The Taqāsīm dataset (MIDI, eight maqāmāt, instrumental
  improvisations performed on different instruments imitated on a keyboard) is "more suitable for your generation task".
  **This is why the project moved from AMICOR to Taqāsīm, and it is the author's approval of our use of the dataset.**
- **Microtones:** implicit in the maqām organisation; AMICOR has no accidentals and the Taqāsīm MIDI has no microtonal pitch bends
  (consistent with [MICROTONAL_SOLUTION_STUDY.md](MICROTONAL_SOLUTION_STUDY.md)).
- **Evaluation advice:** a simple n-gram comparison may not be the best evaluation; BLEU and music-informed statistical distributions
  are a good start, plus subjective evaluation (examples in his dissertation; Lerch et al., 2025, on evaluating generative music AI).
  Our evaluation follows the second and third points (distribution statistics against human continuations, listening tests).
- **Request:** share our results with him, and pass his greetings to our instructors.

## How this evidence is used

- It is an **informal, unblinded expert review by the course instructor**, not the pre-registered blind listening study
  (≥ 3 raters including an Arabic-music expert, paired Wilcoxon). It did not decide the default model: the studio default is LSTM v3, chosen on validation evidence
  ([FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md)); LSTM v1 is the fallback evaluated on the frozen test
  ([FINAL_EVALUATION.md](FINAL_EVALUATION.md)). The review predates the pitch × interval n-gram and the vibrato layer.
- **Separate musician survey (2026-12-03, n = 2):** [MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md). Prof. Bakarji is not counted
  among those respondents.
- It does not review the provisional maqam tuning offsets or the vibrato settings by an Arabic-music specialist; those stay experimental.
- **The dataset comment agrees with our measurements:** the data-efficiency study shows every model improving steadily up to 100% of the
  139 training performances, with no plateau, and rare notes (where Bayati's colour lives) suffering most from scarcity
  ([DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md)). From 25% to 100% of the data LSTM pitch bits/note fall from 2.41 to 1.93 and the
  n-gram's from 2.65 to 2.14, so more maqam-labelled performances — especially from under-represented performers — are the most promising
  next step, ahead of larger models.
