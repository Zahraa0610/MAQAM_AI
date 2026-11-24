# v3 ablation comparison (validation statistics only)

Scope:
- **Checkpoints:** `v3_main`, `v3_no_tempo` and `v3_no_stretch`, all trained on Colab and
  unchanged.
- **Baselines:** LSTM v1 and v2 (saved seed-42 records).
- **Setup:** the same 106 frozen validation tasks, 32-event prompts, seeds 42 and 43,
  T = 1 with a ±12 register guard, and tempo lock, at the real tempo (1×) and with
  prompts slowed 2×. All three v3 runs share one evaluation code path, and re-running
  `v3_main` reproduced its earlier tables exactly.
- **Limits:** no test data was used and no model was retrained. These are statistics,
  not listening results.

Full tables: `models/v3/ablation_comparison/ABLATION.md` (`python -m src.v3.ablation_report`).

## Bayati, real tempo (human reference first)

| | Human | v1 | v2 | v3_main | no_tempo | no_stretch |
|---|---:|---:|---:|---:|---:|---:|
| Ends on tonic (D) | **24.2%** | 11.2% | 25.2% | 6.2% | 9.8% | 16.0% |
| Ends on 4th / 5th | 15.7 / 12.7% | 13.2 / 17.3% | 17.3 / 7.0% | 16.3 / **23.0%** | 14.8 / 12.3% | 10.5 / 15.8% |
| Less-common pitch classes | **8.2%** | 4.1% | 3.1% | 2.9% | 3.1% | 1.9% |
| Pitch-class distance to human (lower is better) | 0 | 0.19 | 0.16 | **0.09** | 0.11 | 0.14 |
| Steps / thirds / leaps of a 4th or more | 65 / 19 / 9% | 70 / 15 / 6% | 69 / 13 / 8% | 69 / 16 / 7% | 69 / 15 / 8% | 69 / 15 / 8% |
| Repeated pitch 4-grams | 14.6% | 10.0% | 7.7% | 8.5% | 10.9% | 10.8% |
| Notes outside prompt register | 17.2% | 13.6% | 20.8% | **16.2%** | 24.1% | 22.8% |
| Pace error at 2× slower (lower is better) | 0 | 0.59 | 0.69 | 0.25 | **0.22** | 0.66 |
| Pitch bits/note (lower is better) | — | 2.041 | 1.970 | **1.842** | 1.854 | 1.980 |

Pace following, measured as the correlation between prompt and continuation notes/s at
1× and 2× (human 0.52): v3_main 0.40 / 0.31, no_tempo 0.35 / 0.32, no_stretch
0.30 / **0.06**, v1 0.01 / 0.01.

## What changes when a component is removed

**Removing time-stretch augmentation (`v3_no_stretch`):**
- **Gain:** Bayati tonic endings rise from 6.2% to 16.0%, +9.8 points over v3_main (95%
  bootstrap over performances: [+0.5, +19.8]; borderline).
- **Loss: tempo following collapses.** At 2× slower prompts it plays 5.8 notes/s against
  the human 3.1. Pace error rises by +0.41 (interval [+0.28, +0.56]), and pace following
  drops to 0.06.
- **Loss: pitch prediction worsens** by 0.11 bits/note (Bayati 1.980, about v2's level).
- **No help on the less-common classes** (1.9%), and more register drift (22.8% vs 16.2%).
- **Verdict:** augmentation is what makes v3 follow tempo and also improves pitch
  prediction. Removing it costs too much.

**Removing tempo conditioning (`v3_no_tempo`):**
- **Mostly equivalent to v3_main:** pitch bits 1.770 vs 1.771; pace error 0.22 vs 0.25
  at 2×; pace following 0.35 / 0.32.
- **Endings:** tonic +3.6 points (interval [−2.8, +10.2]), so no clear change.
- **Trade-off:** more register drift (24.1% outside the prompt range vs 16.2%) and
  slightly shorter loops.
- **Verdict:** in these statistics the explicit tempo input adds little once augmentation
  is present. The model seems to read pace from the durations in its context.

**Neither ablation fixes the less-common pitch classes.** Every model stays at 1.9–4.1%
against the human 8.2%, so the gap doesn't come from tempo or augmentation. v3_main has
the closest overall pitch-class distribution (0.09), but it under-uses exactly the
modulation colours (+1, +4) that distinguish Bayati performance.

**v3_main's cadence pattern.** Bayati phrases end on the fifth (A) 23.0% of the time
against the human 12.7%, and on the tonic far less often. The ablations move part of
that mass back to the tonic.

## Caveats

- **One training run per configuration.** Run-to-run variation is unknown, so modest
  differences (most interval-crossing rows) may be noise. Only effects whose interval
  excludes zero are treated as findings: no_stretch's pace collapse and its tonic-ending
  gain.
- **Small sample:** 10 Bayati validation performances. Endings are one note per task.
- **Proxies only:** "ends on tonic" and "less-common pitch classes" are 12-tone
  statistics. They can't judge maqam correctness or cadence quality the way a listener
  can.

## Recommendation

**Don't change the default model or retrain from these statistics alone.** One targeted
future change is justified, conditionally, if the blind listening test confirms that
v3_main's Bayati phrase endings sound weak:

1. **`v3_stretch_moderate`:** keep augmentation (it carries tempo following and pitch
   gains) but soften it: `stretch_probability` 0.5 and range 0.8–2.5.
   - Success means: Bayati tonic endings ≥ 15%, pace error at 2× ≤ 0.278, and pitch bits
     ≤ v3_main + 0.02.
   - Train **two seeds** of it and of v3_main, so run-to-run variation can be measured.
2. **Possible simplification:** drop the tempo input, because no_tempo matches v3_main on
   most statistics. Decide only after listening, given its higher register drift.
3. **Separate future work for the less-common pitch classes**, which none of these
   changes affects. Candidates: performance-level weighting of the modulation-rich
   Johnny recordings, or more Bayati data with Hijaz/Saba passages, with expert input on
   whether +1/+4 are intended modulations.

Until listening ratings exist, v1 remains the website default and v3 stays out of the
studio.
