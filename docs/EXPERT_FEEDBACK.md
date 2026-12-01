# Expert feedback on generated outputs

## Prof. Joseph Bakarji (course instructor; integration of AI with music), review on 2026-11-26

- **What happened:** Prof. Bakarji reviewed MAQAM AI's generated output and **confirmed the output** (as reported by the team).
- **Comment:** improvements could be made if the **dataset were bigger**.
- **Earlier feedback from him** that shaped this round: pitch bends make melodies sound more Arabic
  ([EXPRESSIVE_PITCH_BEND_STUDY.md](EXPRESSIVE_PITCH_BEND_STUDY.md)); try n-grams on melodic direction and justify N
  ([DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md)); quantify jumps per temperature ([temperature study](figures/temperature_study/REPORT.md)).
- **Date of the review:** 26 November 2026 (recorded in this file on 1 December 2026).
- **What he heard:** generated continuations from all models in the studio at the time: LSTM v1 (default), LSTM v2, the two
  experimental LSTM v3 checkpoints and the n-gram baseline. (The pitch × interval n-gram and the vibrato layer were added on
  1 December 2026, after this review.)
- **Further remarks:** none recorded beyond the dataset-size comment.

## How this evidence is used

- It is an **informal, unblinded expert review by the course instructor**, not the pre-registered blind listening study
  (≥ 3 raters including an Arabic-music expert, paired Wilcoxon). Model selection rules are therefore unchanged: LSTM v1 stays the default
  by the documented fallback and by the validation and test results ([FINAL_EVALUATION.md](FINAL_EVALUATION.md)).
- It does not review the provisional maqam tuning offsets or the vibrato settings by an Arabic-music specialist; those stay experimental.
- **The dataset comment agrees with our measurements:** the data-efficiency study shows every model improving steadily up to 100% of the
  139 training performances, with no plateau, and rare notes (where Bayati's colour lives) suffering most from scarcity
  ([DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md)). From 25% to 100% of the data LSTM pitch bits/note fall from 2.41 to 1.93 and the
  n-gram's from 2.65 to 2.14, so more maqam-labelled performances — especially from under-represented performers — are the most promising
  next step, ahead of larger models.
