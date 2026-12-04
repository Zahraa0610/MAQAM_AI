# Direction- and interval-based n-grams

*Validation only (the frozen test set was not used). Answers two points of Prof. Bakarji's feedback: "investigate
applying n-grams to melodic direction instead of notes" and "explain and justify the current value of N".*

**Code:** [src/motion_ngram.py](../src/motion_ngram.py), [src/motion_study.py](../src/motion_study.py), tests in
[tests/test_motion_ngram.py](../tests/test_motion_ngram.py). **Outputs (private model folder):**
`models/motion_ngram_v1/{selection,products,generation,generation_with_products}/`.

**Reproduce:**
```
python -m src.motion_study select      # ~2 min CPU: orders 1-6 x 3 representations, LSTM v1/v2 on the same targets
python -m src.motion_study product     # pitch x interval product (teacher-forced, paired CIs)
python -m src.motion_study generate --output models/motion_ngram_v1/generation_with_products   # ~1 min
```

## 1. What N is in the existing baseline (verified in code and artifacts)

| Question | Answer (source) |
|---|---|
| Model | Interpolated Kneser–Ney n-gram, one model per maqam (`src/ngram.py`, `NGramModel`) |
| N | **4** (`models/ngram_v1/metadata.json`, file names `*_order4.json.gz`) |
| Context | **the 3 preceding events** (N − 1); shorter histories are padded with `<BOS>` |
| What a token is | one event: `N:<pitch offset from the fixed tonic>:<duration bin>` (45 offsets + UNK, 8 log-spaced bins), `R:r1`/`R:r2` rests, `<BREAK>` (silence > 1 s), `<EOS>` — 374 tokens. Pitches are **tonic-relative** (Rast C4 = 0, Bayati D4 = 0), and pitch and duration are predicted **jointly** |
| Smoothing | absolute discount D = n1 / (n1 + 2 n2) per order; highest order uses raw counts, lower orders continuation counts; recursion ends in a uniform distribution over every emittable token, so no event has zero probability |
| Backoff | interpolated: every order contributes, weighted by D · (distinct continuations) / count; an unseen history contributes nothing at that level |
| How N was chosen | Notebook 05: orders 1–6 on validation; **smallest order whose combined cross-entropy minus the best is within one paired performance-bootstrap SE of that difference** (1,000 resamples of the 20 validation performances) |

**Re-derived here:** with the same rule the pitch representation again selects **N = 4** (4.6985 bits/event, 0.0026 bits above
order 6, paired SE 0.0034), and reproduces the published 4.698 bits/event exactly. Orders 4–6 differ by < 0.003 bits, while
the full 3-event context is seen in training for only 62% of validation targets (15% at N = 6): longer contexts add parameters
(179k → 489k entries) without measurable gain, which is why the simplest adequate order is 4.

*Caveat we found:* the "SE" matters. Using the SE of each order's **absolute** score (±0.14 bits, dominated by differences between
performances) instead of the paired difference would select N = 3. Notebook 05's paired rule is the right one for comparing orders on
the same performances, and we keep it; the looser variant is reported as a sensitivity check.

## 2. Three representations of the same events

Only the way a **note** is written changes; rests, breaks, EOS and the 8 duration bins are identical, so rhythm is modelled the same way.

| Representation | Note token | Example C → D → E → D → D |
|---|---|---|
| pitch (control) | `M:<offset>:<dur>` | +0 +2 +4 +2 +2 |
| direction | `M:<UP/DOWN/SAME/START>:<dur>` | START UP UP DOWN SAME |
| signed interval | `M:<semitones/START/OOV>:<dur>` | START +2 +2 −2 0 |

**Boundaries:** the melodic chain restarts (token `START`) at the start of a performance or prompt, after `<BREAK>` and after an
unknown pitch, so no direction or interval is computed across an unrelated phrase boundary. Short rests keep the chain.
Intervals never seen in training become `OOV`. Intervals are transposition-invariant by construction.

### From a direction back to a note (probabilistic formulation)

With motion token *m*, duration *d*, previous chain pitch *q* and maqam *k*:

P(N:p:d | h) ∝ Σ_m P_ngram(M:m:d | motion history) · E(p | m, q, k)

- **SAME:** p = q. **UP / DOWN:** E(p | dir, q, k) = (c(q→p) + β·Q(p)) / (c(q, dir) + β) over pitches above / below q, where c counts
  this maqam's training transitions and Q is the maqam's training distribution of interval sizes for that direction (+0.5), renormalised
  over feasible pitches; β = 4 was fixed before any result.
- **interval:** p = q + m (deterministic); `OOV` spreads uniformly over pitches whose interval was never seen.
- **START:** the maqam's training distribution of phrase-initial pitches.
- Motion tokens impossible in the current state (START inside a chain, UP from the top pitch, …) get zero mass and the rest is
  renormalised. **Every model therefore yields a proper distribution over the same 374 original events**, which makes bits/event,
  pitch bits/note (duration marginalised, the v3 definition), pitch top-1 and direction top-1 directly comparable. Representation-native
  perplexities (46 vs 406 vs 374 tokens) are *not* comparable and are not used.

## 3. Order selection (validation, common 374-event space)

![order selection](figures/final/fig_order_selection.png)

| Model (selected N) | bits/event | pitch bits/note | pitch top-1 | direction top-1 | full-context coverage | entries |
|---|---|---|---|---|---|---|
| pitch n-gram (4) | 4.698 | 2.145 | 52.7% | 67.9% | 61.8% | 179,207 |
| direction n-gram (3) | 4.662 | 2.430 | 44.1% | 65.0% | 99.7% | 13,627 |
| interval n-gram (4) | 4.376 | 1.982 | 55.0% | 70.0% | 73.1% | 141,431 |
| **pitch × interval** (4, 4) | **4.125** | **1.833** | **57.2%** | **70.9%** | – | 320,638 |
| LSTM v1 | 4.142 | 1.942 | 53.7% | 68.2% | – | 175,622 params |
| LSTM v2 | 4.076 | 1.871 | 55.4% | 69.8% | – | 175,622 params |

Paired differences (performance bootstrap, 95% CI, nats; negative = better):

| Comparison | Δ per event | Δ pitch per note | Δ pitch top-1 |
|---|---|---|---|
| direction − pitch n-gram | −0.038 [−0.098, +0.034] | **+0.152 [+0.123, +0.189]** | −7.0 pp |
| interval − pitch n-gram | **−0.216 [−0.371, −0.069]** | −0.095 [−0.200, +0.010] | +0.2 pp |
| pitch × interval − pitch n-gram | **−0.397 [−0.515, −0.291]** | **−0.216 [−0.309, −0.136]** | +4.5 pp |
| pitch × interval − LSTM v1 | −0.011 [−0.042, +0.021] | **−0.076 [−0.101, −0.048]** | +3.5 pp |
| pitch × interval − LSTM v2 | +0.034 [+0.001, +0.064] | −0.026 [−0.044, −0.008] | +1.8 pp |

**Reading:** direction alone throws away interval size: its pitch prediction is clearly worse (it has to guess the size from the
emission table), though its context is almost always seen in training (99.7% coverage at N = 3; 46-token vocabulary). Intervals keep
the size and generalise across register, so the interval model predicts events better than the pitch model.

## 4. Free generation (106 validation tasks × 3 seeds, 32 events, studio "balanced" decoding T = 1, register guard ±12)

![intervals](figures/final/fig_generation_intervals.png)

| Model | distance to human (95% CI) | jump TVD | range | rare pitch classes | Bayati colour | longest training copy |
|---|---|---|---|---|---|---|
| human | 0 | 0 | 12.2 | 7.7% | 13.8% | 11.1 |
| LSTM v1 | **0.162 [0.122, 0.279]** | 0.077 | 13.5 | 4.1% | 6.0% | 9.9 |
| LSTM v2 | 0.162 [0.123, 0.293] | 0.094 | 12.9 | 3.3% | 4.4% | 10.1 |
| pitch × interval | 0.349 [0.282, 0.493] | 0.066 | 15.8 | 7.3% | 9.3% | 9.9 |
| interval n-gram | 0.476 [0.441, 0.555] | 0.061 | 14.6 | **27.0%** | 29.1% | 7.5 |
| pitch n-gram | 0.478 [0.398, 0.622] | 0.067 | 17.8 | 4.5% | 6.1% | 9.8 |
| direction n-gram | 0.498 [0.437, 0.643] | 0.072 | 18.1 | 5.3% | 6.6% | 8.1 |

*Distance to human = mean over 14 statistics (direction shares, run length, direction changes, jump size, leaps, range, drift,
distinct pitches, repetition, loops, rare pitch classes, pitch-class distance, rests) of |model − human| / human SD, averaged per
performance.*

**Findings**
1. **The interval model loses the maqam.** With no absolute pitch anchor, 27% of its notes fall on pitch classes that make up < 2%
   of the maqam's training notes (human 7.7%). Its high "Bayati colour" share is a by-product of this wandering, not modulation.
   Teacher-forced prediction hides this: one step from real music, the anchor is always correct.
2. **Mitigation tested:** a product of experts P ∝ (P_pitch · P_interval)^½ restores the scale (rare pitch classes 7.3%) while keeping
   the interval model's local motion. It is closer to human than every single n-gram (0.349 vs ≥ 0.476) and keeps more Bayati colour
   than the pitch n-gram (+3.1 pp, CI [+0.7, +5.3]). The three-expert variant (+ direction) is exploratory.
3. **Better prediction ≠ better generation, again.** Pitch × interval predicts validation pitches better than LSTM v1, yet its free
   continuations are still clearly further from human statistics (paired difference LSTM v1 − product −0.186 [−0.253, −0.119]):
   too wide a range and too many distinct pitches. The LSTM's 64-event memory controls register; a 3-event context cannot.
4. **Copying:** motion models copy shorter training passages than the pitch models; all models copy less than the human musicians'
   own continuations share with the training set (see [RESPONSIBLE_ML.md](RESPONSIBLE_ML.md)).

## 5. Limited data (approved constraint)

Interval information is the most data-efficient (full curves in [DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md)): pitch × interval
trained on **25%** of the training performances (2.12 ± 0.04 pitch bits/note over 5 subset draws) matches the original pitch n-gram trained
on **100%** (2.14) and is clearly better from 50% on (1.98); on rare notes the interval model is 1.6–2.8 bits better than the pitch model at
every data size.

## 6. Decision

- **Added to the studio** as "n-gram: pitch × interval (new baseline)", clearly labelled; the original n-gram stays selectable.
- **Not the default:** at the time of this study (2026-12-01), LSTM v1 remained the default because its free continuations are closest to human statistics; the decision rule for
  the default (listening ratings) is unchanged.
- **Negative result kept:** direction-only modelling does not improve generalisation in pitch terms; its value here is as an
  explanation of *why* relative information helps (interval size, not just direction, carries it) and as a compact, fully-covered model.
- **Answer for the professor:** relative melodic representations do generalise better under limited data — but only when combined with
  an absolute pitch anchor; direction alone is too coarse.
