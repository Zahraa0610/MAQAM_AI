# Bayati melodic weaknesses: investigation (validation-only)

Sources:
- `python -m src.v3.bayati_diagnostics` → `models/v3/diagnostics/BAYATI_DIAGNOSTICS.md`
- `python -m src.v3.compare` → `models/v3/comparison/COMPARE.md`

Scope: no training, no weight changes, no test data. Pitch classes are 12-tone offsets
from the fixed tonic (Bayati D). No music-theory rule is assumed: phrases legitimately end
on several degrees.

## 1. The headline "tonic ending" numbers measure the wrong thing

- **The metric:** "ends on tonic" (human 24.2%, v1 11.2%, v2 25.2%, v3 6.2%) is the
  **last note of a fixed 32-event window**.
- **Windows rarely end at phrases:** none of the 51 human Bayati validation windows ends
  at a phrase break (Rast: 1 of 55). It describes a mid-phrase note at an arbitrary cut.
- **It's also seed-sensitive:** with seed-controlled baselines (seeds 42 and 43 instead of
  one saved seed), v2's window-final tonic share is 16.2%, not 25.2%.
- **True phrase endings tell a different story.** A phrase ending here is a note directly
  followed by a phrase break; human counts are small within 32 events.

| Bayati, real tempo | Human (all validation phrases) | v1 | v2 | v3_main |
|---|---:|---:|---:|---:|
| Phrase ends on the tonic | 44.4% (72 phrase ends) | 25.0% (n 17) | 44.6% (n 25) | 41.7% (n 17) |

- **Training data agree:** Bayati phrases end on the tonic 40.2% of the time (Rami 34%,
  Johnny 64%); the 5th accounts for 12.9%.
- **Conclusion:** when v3 actually closes a phrase, it chooses the tonic about as often as
  the musicians. The sample is small, so treat this as "no evidence of a phrase-ending
  defect", not proof of correctness.

## 2. Why v3 "favours the 5th": the melody dwells there, mid-phrase

- **More time on the 5th overall:** v3_main spends more of all its Bayati notes on the 5th
  (A) than humans: 16.3% vs 11.7–13%. So a window cut lands on A more often (24.5% of
  v3's window-final notes).
- **The tendency is learned, but only slightly:** teacher-forced (no sampling), v3
  predicts the 5th for 13.1% of notes against 11.5% actual, a small over-prediction.
  Tonic predictions are exactly calibrated (15.2% vs 15.2%).
- **No ending rule is warranted:** this is a mild register tendency, not an ending rule
  to override.

## 3. Missing modulation colours come from free-running drift, not missing knowledge

- **The model knows them:** teacher-forced, v3 predicts the less-common Bayati classes
  (+1, +4, +6, +11; Hijaz/Saba colours) for 7.1% of notes against 8.1% actual; for the
  modulation-rich Johnny group, 15.1% vs 16.5%.
- **They fade in free generation** (share of notes in those classes, by position):

| | Prompt | Events 1–8 | 9–16 | 17–24 | 25–32 |
|---|---:|---:|---:|---:|---:|
| Human continuation | 8.9% | 12.6% | 15.7% | 12.0% | 13.8% |
| v3_main | 8.9% | 8.5% | 5.3% | 4.5% | 3.7% |
| LSTM v1 | 8.9% | 6.0% | 5.5% | 4.8% | 5.1% |

- **Interpretation:** v3 inherits modulation colours from the prompt, then drifts back to
  the core scale as its own output fills the context, which is classic exposure bias.
  Humans move *into* those regions. v1 is lower from the start.
- **Neither ablation fixes this:** no-tempo 7.8% → 2.9%; no-stretch 6.3% → 3.8%.

## 4. Training balance and tonic representation

- **Johnny vs Rami:** Johnny Bayati recordings carry most of the modulation material (8.7%
  less-common classes vs Rami 4.7%) and end phrases on the tonic far more (64% vs 34%).
  v3's maqam × group balance already gives Johnny about half of the Bayati training
  windows.
- **Tonic outliers:** 2 of 25 Bayati training files (with at least 5 phrase ends) end
  phrases on the 5th or 4th more than on the tonic: 0095 (nay) and 0067 (accordion: 0%
  tonic, 31% on the 4th). They're candidates for expert tonic review, alongside the
  three already-excluded conflict files. Two files are too few to explain model behaviour.
- **Prompt-dependent cadences:** all models under-predict the tonic at phrase-final notes
  under teacher forcing (≈31% vs 44% actual). A note's pitch is predicted before the model
  knows a break follows, so this is expected for every model and isn't v3-specific.

## 5. Phrase-ending strategy: not justified by this evidence

- **The options considered:** inference-time cadence adjustments, such as stopping at the
  model's own phrase break or re-weighting final pitches.
- **Why not:** at true phrase ends v3 already matches human tonic rates, and its learned
  pitch distribution is calibrated. Forcing endings would change behaviour that looks
  correct, to fix a statistic that was mostly a windowing artefact.
- **What the stop-at-own-break test showed:** v3 stopped within 48 events in only about
  20% of continuations. When it did, its endings were 30% tonic and 15% 5th (n 20), in
  line with the training distribution.
- **Kept as a diagnostic:** `generate(..., stop_at_break_after=N)` exists for analysis
  only and is off by default.

## 6. What the evidence supports

- **Train against the drift.** Keep v3's representation; give it more examples of entering
  and sustaining modulation passages (experiment `v3_modulation`), plus softer
  augmentation (`v3_stretch_moderate`) and seed replicates so run-to-run variation is
  known. See `OVERNIGHT_PROGRESS_2.md`.
- **Replace "last note = tonic" as a headline metric** with phrase-final tonic share and
  late-continuation modulation share. Both are in `src.v3.compare`.
- **Listening decides.** None of these statistics shows musical quality.
