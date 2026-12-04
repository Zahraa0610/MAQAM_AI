# Research and evaluation index

Every study in the repository, including negative results, which are kept on purpose. Paths are relative to `docs/`.

**Two kinds of evidence; do not mix them.**
- **Frozen test benchmark (run once on 1 December 2026):** LSTM v1, LSTM v2, the pitch n-gram and the pitch × interval n-gram.
  [FINAL_EVALUATION.md](FINAL_EVALUATION.md).
- **Validation only (also used for selection):** everything about Experimental LSTM V3, the final product model.
  [FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md).

## Overview

| Topic | Document | Key result |
|---|---|---|
| Whole project | [MAQAM_AI_MASTER_REPORT.md](MAQAM_AI_MASTER_REPORT.md) | System, data, models (§C), completed work (§D), limitations (§E), reproduction (§G) |
| Status and verification log | [FINAL_PROJECT_STATUS.md](FINAL_PROJECT_STATUS.md) | Test counts and what remains open |

## Frozen test and model comparisons

| Topic | Document | Key result |
|---|---|---|
| **Frozen test benchmark** | [FINAL_EVALUATION.md §5](FINAL_EVALUATION.md) | v1 − pitch n-gram −0.260 [−0.340, −0.161]; v1 − pitch × interval −0.155 [−0.219, −0.059]; v2 − v1 +0.003 [−0.038, +0.041] (inconclusive) |
| Frozen protocol and manifest | [configs/final_evaluation/manifest_v1.json](../configs/final_evaluation/manifest_v1.json), [src/final_evaluation.py](../src/final_evaluation.py) | Approved by both team members; test guard requires the manifest hash |
| LSTM v1 vs v2 (longer training) | [MAQAM_AI_MASTER_REPORT.md §C](MAQAM_AI_MASTER_REPORT.md), [FINAL_EVALUATION.md](FINAL_EVALUATION.md) | v2 predicts better (1.942 vs 2.006 test bits/note) but generates no better |

## n-gram studies

| Topic | Document | Key result |
|---|---|---|
| **N-gram order selection** (N = 4) | [DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md), Notebook 05 | Smallest order within one paired bootstrap SE of the best |
| **Direction and interval n-grams** | [DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md), [src/motion_ngram.py](../src/motion_ngram.py) | Direction alone is worse (2.430 bits/note); interval alone drifts off the maqam |
| **Hybrid pitch × interval n-gram** | same | Best n-gram prediction (1.833 validation) but generates further from human than LSTM v1 |

## LSTM v3 (validation only)

| Topic | Document | Key result |
|---|---|---|
| **v3 validation and final selection** | [FINAL_MODEL_SELECTION_STUDY.md §4](FINAL_MODEL_SELECTION_STUDY.md) | Pitch 1.766 vs 1.942 bits/note; rhythm distance 0.884 vs 1.442 |
| Joint vs factorized tokens | [v3_experiment.md](v3_experiment.md), [src/v3/representation.py](../src/v3/representation.py) | 374 joint tokens vs 87 factorized tokens (2 per note) |
| Rhythm and articulation | [FINAL_MODEL_SELECTION_STUDY.md §4](FINAL_MODEL_SELECTION_STUDY.md) | Detached notes: v1 3%, v3 23%, human 26%. Isolation test: the v1/v3 difference is mostly rhythm |
| Tempo conditioning and time-stretch augmentation | [v3_experiment.md](v3_experiment.md), [MASTER_REPORT §C](MAQAM_AI_MASTER_REPORT.md) | Tempo correlation with 2× slower prompts: v3 0.37 vs v1 0.01; removing augmentation breaks tempo following |
| **Scheduled sampling** (negative) | [v3_scheduled_sampling.md](v3_scheduled_sampling.md) | −0.022 bits/note, but Bayati colour still fades; pre-registered verdict "not supported" |
| **Modulation oversampling** (negative) | [FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md), [v3_scheduled_sampling.md](v3_scheduled_sampling.md) | Failed its pre-set check |
| **Model combination** (negative) | [FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md) | Better prediction (1.76 → 1.58–1.69) but no generation gain and less Bayati colour |
| **Reranking** (negative) | [FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md) | Did not meet its improvement criterion |

## Decoding, data and pitch

| Topic | Document | Key result |
|---|---|---|
| **Temperature study** | [figures/temperature_study/REPORT.md](figures/temperature_study/REPORT.md), [src/temperature_study.py](../src/temperature_study.py) | T = 1.0–1.1 keeps note-to-note jumps within human variation; low T loops |
| **Data efficiency / scarcity** (approved constraint) | [DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md), [src/data_efficiency.py](../src/data_efficiency.py) | Nested 25–100% subsets; all curves still improving at 100%; rare notes suffer most |
| Microtonality: what was lost | [MICROTONAL_SOLUTION_STUDY.md](MICROTONAL_SOLUTION_STUDY.md), [MICROTONAL_INTEGRATION_REPORT.md](MICROTONAL_INTEGRATION_REPORT.md) | Half-flats lost at transcription; optional rule-based tuning |
| **Audio microtonality** (Cairo 1932 recordings) | [AUDIO_MICROTONALITY_EXPERIMENT.md](AUDIO_MICROTONALITY_EXPERIMENT.md), [AUDIO_MICROTONALITY_FEASIBILITY.md](AUDIO_MICROTONALITY_FEASIBILITY.md), Notebook 09 | Rule layer 20.4 ¢ vs neural 20.0 ¢ on half-flats: a tie, so nothing was integrated |
| **Expressive pitch bends / vibrato** | [EXPRESSIVE_PITCH_BEND_STUDY.md](EXPRESSIVE_PITCH_BEND_STUDY.md) | Source bends are ornaments in 23/159 files (vibrato, not microtones); optional vibrato layer |

## Failures and rejected approaches

| Topic | Document | Key result |
|---|---|---|
| **Failure analysis** | [MASTER_REPORT §E](MAQAM_AI_MASTER_REPORT.md), [FINAL_MODEL_SELECTION_STUDY.md §4](FINAL_MODEL_SELECTION_STUDY.md), [MAQAM_CONSISTENCY.md](MAQAM_CONSISTENCY.md) | Fewer characteristic Bayati colour notes in long continuations (V3 6.0% vs human 15.1%); the output stays in Bayati but is plainer; 4 mitigations were tested and did not meet their criteria |
| Rejected maqam-label detector | [RESPONSIBLE_ML.md §C](RESPONSIBLE_ML.md), [src/maqam_check_audit.py](../src/maqam_check_audit.py) | 74.5% accuracy, 14–33% false alarms → not deployed |

## Figures, configurations and notebooks

- **Figures:**
  - [docs/figures/final/](figures/final/) (order selection, generation intervals, learning curves, pitch-bend survey);
  - [docs/figures/final_selection/](figures/final_selection/) (why v3 differs);
  - [docs/figures/temperature_study/](figures/temperature_study/);
  - [docs/figures/audio_microtonality/](figures/audio_microtonality/).
- **Configurations:**
  - [configs/taqasim_v1/](../configs/taqasim_v1/) (frozen split and tasks);
  - [configs/taqasim_v3/](../configs/taqasim_v3/);
  - [configs/final_selection/](../configs/final_selection/) (rules fixed before results);
  - [configs/final_evaluation/](../configs/final_evaluation/).
- **Notebooks** ([notebooks/](../notebooks/)):
  - 03–04: Taqāsīm exploration and preprocessing;
  - 05: n-gram;
  - 06: LSTM v1;
  - 07: v3 on Colab;
  - 08: scheduled sampling on Colab;
  - 09: audio microtonality on Colab;
  - 01–02: the earlier AMICOR dataset.
- **Private outputs:** the raw run outputs under `models/` (per-run reports, generated samples) are private and git-ignored. The
  documents above report their numbers; see [REPRODUCIBILITY.md §3](REPRODUCIBILITY.md#3-data-and-checkpoints).

## Types of evaluation (kept separate throughout)

| Type | What it measures | Where |
|---|---|---|
| 1. Next-token prediction | bits/event and pitch bits/note on held-out notes (teacher forcing) | [FINAL_EVALUATION.md](FINAL_EVALUATION.md), [FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md) |
| 2. Autoregressive generation | the model's own continuations: loops, jumps, register, pace | same, [figures/temperature_study/REPORT.md](figures/temperature_study/REPORT.md) |
| 3. Symbolic similarity to human statistics | standardized distance over 14 pitch statistics and 6 rhythm statistics, with paired bootstrap CIs | same |
| 4. Human listening judgements | musician ratings on a 1–5 scale (n = 2); expert review | [user_evidence/MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md), [EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md) |
| 5. Practical usefulness | self-reported usability for composing (2/2 usable with minor editing) | same |
| Engineering reliability | 54 end-to-end cases, latency | [RELIABILITY_TEST_REPORT.md](RELIABILITY_TEST_REPORT.md) |

Better prediction (type 1) did not always mean better generation (types 2–3): the pitch × interval n-gram predicts pitch better than LSTM v1 but generates further from the musicians.
