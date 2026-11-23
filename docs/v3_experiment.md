# taqasim_v3 experiment: design, audit evidence and evaluation plan

Status (2026-11-22, overnight):
- Implemented and tested.
- **Not trained**; no full training was launched.
- No v3 result exists yet, and nothing below claims better music.

## 1. Audit: Bayati weaknesses (training/validation data only; no test data)

### Data

| | Rast | Bayati |
|---|---:|---:|
| Training performances (Rami / Johnny) | 70 (40 / 30) | 69 (41 / 28) |
| Training events | 46,849 | 43,583 |
| Median performance pace (notes/s) | 5.27 | 5.08 |
| Pace range (notes/s) | 3.39–7.08 | 2.80–7.43 |
| Notes longer than 3.2 s | about 1 in 1,000 | about 1 in 1,000 |

- **Tonic evidence:** all three Notebook 04 tonic **conflicts** are Bayati training files.
  - 0077 (violin, final C) and 0084 (qanun, final F) both have pitch-class profiles that
    fit a tonic of C.
  - 0087 (qanun) ends on A.
  - 15 of the 16 fourth/fifth-ambiguous files are Bayati.
  - If these files are on another tonic, their tonic-relative offsets disagree with the
    rest of the Bayati data.
- **Pitch representation:** Bayati's half-flat second is written as E (+2), as in v1.
  - The training-rare Bayati classes are +1, +4, +6 and +11 (each under 2% of notes).
  - +1 with +4 is the Hijaz-on-D colour (E♭, F♯); +4 is also Saba's G♭. These look like
    genuine Bayati-family modulations, not errors.
  - Johnny validation files use them heavily (nay 34% of notes, violin 29%).

### Model behaviour (validation)

- **Prediction:** LSTM v1 Bayati validation loss is 4.21 bits/event vs 4.04 for Rast.
  Pitch alone costs 2.04 vs 1.80 bits/note (v2: 1.97 vs 1.72).
- **Johnny group:** v2's gain came only from Rami; Johnny got slightly worse (4.60 → 4.62).
- **Under-used modulation colours:** human Bayati continuations put 13.5% of notes in the
  training-rare classes; the LSTM puts 6.2% (Rast: 1.8% human vs 2.6% LSTM). Bayati
  continuations also end on the tonic less often (13.7% vs 17.6% human).
- **Pace:** both LSTMs ignore the prompt's pace. Across tasks, prompt and continuation
  notes/s correlate at r ≈ 0.0, against r = 0.52 for humans. Pace matching in the website
  only rescales time afterwards.
- **Long notes:** v1's 8 duration bins stop at 0.944 s, so every long held note shares
  `d8` (decoded at about 1.0 s).

## 2. v3 design (all statistics fitted on training performances only)

| Change | Why (from the audit) | Where |
|---|---|---|
| Factorized tokens: `P:<offset>` then `D:<bin><articulation>`; `R:<bin>`; `B:<bin>` | Separates pitch choice from rhythm; 87 tokens instead of a 374-token product | `src/v3/representation.py` |
| 16 log-spaced note bins, 0.5th–99.9th percentile (0.018–3.27 s) | Long notes get their own classes; top-bin median is 3.2 s vs v1's 1.0 s | same |
| Articulation flag: detached if v1 merged a silent gap of ≥ 50 ms into the note | v1 lost this; restores legato vs staccato | same |
| 3 rest bins (medians 0.24 / 0.44 / 0.77 s) and 3 break bins (1.33 / 2.73 / 4.63 s) | v1 had 2 rests and a single fixed 1.5 s BREAK | same |
| Causal local-tempo condition: median within-phrase IOI of the previous 16 notes, 8 fixed buckets (0.08–0.37 s) plus "unknown" | The models ignore prompt pace; fixed edges because training pace only spans about 0.09–0.15 s | `representation.py`, `model.py` |
| Time-stretch augmentation (70% of windows, log-uniform 0.7–3.0×) | Puts real training examples in slow tempo buckets, like slow uploads | `train.py` |
| Maqam × dataset-group balanced sampling | Johnny is the minority group and where Bayati modulation lives | `train.py` |
| Exclude the 3 tonic-conflict Bayati files from training | Inconsistent tonic-relative pitches (expert confirmation pending; reversible) | `configs/taqasim_v3/data_filter.json` |
| 2-layer LSTM, hidden 256, dropout 0.3, AdamW + warmup/cosine, early stopping on validation bits/event | 988k parameters for 170k training tokens; kept modest on purpose | `model.py`, `train.py` |

**Unchanged:**
- Split identities: they are verified against `configs/taqasim_v1/split_freeze.json`.
- The 45-offset pitch vocabulary, the tonic references, and the frozen validation tasks
  (v3 events map one-to-one to v1 events, so task indices are reused).
- The v3 package contains **no test performances**.

**Incompatible by design:** v1/v2 checkpoints can't load v3 data, and vice versa.

### Experiments (`configs/taqasim_v3/experiments/`)

1. `v3_main`: the proposal.
2. `v3_no_tempo`: ablation with the tempo condition always "unknown".
3. `v3_no_stretch`: ablation without augmentation.
4. Optional `v3_keep_conflicts`: keeps the three conflict files. Build it with
   `python -m src.v3.build --filter configs/taqasim_v3/data_filter_keep_conflicts.json --output data/processed/taqasim_v3_keep_conflicts`,
   then `python -m src.v3.package_colab --data data/processed/taqasim_v3_keep_conflicts --output dist/maqam_v3_keep_conflicts_bundle.zip`.

**Cost:** about 0.62 s/step on this laptop CPU, so a full 80-epoch budget is about 80
minutes on CPU. On a Colab T4 the estimate is 10–20 minutes per run (not measured).

## 3. Evaluation plan, fixed before any v3 result (validation only)

`python -m src.v3.evaluate --checkpoint models/v3/v3_main/best.pt --listening` produces
everything below. The same command evaluates each ablation.

### A. Objective checks (proxies)

| Check | Baseline to beat | Pass condition |
|---|---|---|
| Pitch bits per note on the same validation notes (v1/v2 summed over duration bins) | v1 1.942 (Bayati 2.041), v2 1.871 (Bayati 1.970) | v3 ≤ v2 overall and for Bayati |
| Pace following without post-hoc matching: corr(log prompt n/s, log continuation n/s) | v1 0.01, human 0.52 | r ≥ 0.30 at 1× and 2× |
| Pace error at 2× slower prompts | v1 + website pace matching 0.278 | ≤ 0.278 without matching |
| Bayati training-rare pitch-class share, 32-event continuations | human vs v1 (`COMPARISON.md`) | closer to human than v1 |
| Repetition, leaps, register drift, rests/breaks | human reference | no metric more than 1.5× further from human than v1 |
| MIDI integrity | — | 0 overlaps, 0 non-positive notes |

**Fairness notes:**
- All models use the same tasks, prompts (32 events), length (32), decoding (T = 1, ±12
  register guard) and metric code.
- v1/v2 see at most 64 events of context, while the v3 likelihood is computed with full
  running state (generation uses only the 32-event prompt for every model). Report pitch
  bits with this caveat.
- v1/v2 generation rows come from the saved seed-42 records; v3 uses seeds 42 and 43.

### B. Blind listening test (decides quality)

- **Material:** `models/v3/v3_main/evaluation/listening_package/` has 8 validation
  excerpts (2 per maqam × dataset group) and 4 versions each, labelled A–D: human (exact
  source timing), v1 website default (T1, guard, pace matched), v2 (same settings) and v3
  (T1, guard, tempo lock).
- **Rendering:** every file plays the same exact human prompt, then the continuation.
- **Raters:** at least 3, ideally including one Arabic-music expert. Ratings 1–5 on
  continuity, maqam coherence, melodic/phrase quality, rhythmic naturalness and overall.
  Letters are shuffled per excerpt; remove `PRIVATE_answer_key.json` before sending.
- **Analysis:** per rater, average the two excerpts of each cell; Wilcoxon signed-rank
  test v3 vs v1 on "overall" across raters × excerpts, reported overall **and for Bayati
  separately**, with effect sizes. No p-value hunting across criteria: "overall" is the
  primary outcome; the others are descriptive.
- **Analysis command:** `python -m src.v3.listening_analysis --key <package>/PRIVATE_answer_key.json --ratings <one CSV per rater>`
  implements this section exactly, including the minimum of 3 raters.
- **Decision rules:**
  - v3 may become **selectable** in the studio if its mean overall rating is ≥ v1 overall
    and for Bayati, and no criterion is more than 0.5 points below v1.
  - Replacing the **default** model needs these ratings **and** your explicit approval.
  - If v3 fails, v1 stays the default, and the ablations show which change hurt.

### C. Final test set

Run the frozen test evaluation **once**, after A and B have frozen the model and decoding
settings.

## 4. Known limitations

- Pitch is still 12-tone: half-flat degrees are written keys, so v3 cannot improve
  intonation.
- Tempo conditioning describes local pace, not metre or rhythmic mode (iqa').
- The three-file exclusion and the half-flat interpretation need expert confirmation.
- The website can serve a v3 checkpoint (`src/v3/serve.py`, `kind: "lstm_v3"`), but v3 is
  deliberately not in `app/backend/inference_config.json` until a trained checkpoint
  passes the listening test.
