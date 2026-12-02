# Audio microtonality: experiment and method comparison

*Branch `experiment/audio-microtonality`, 2026-12-02. Experimental. Production, LSTM v1, the frozen test set and the
final evaluation are untouched. Feasibility and data sources: [AUDIO_MICROTONALITY_FEASIBILITY.md](AUDIO_MICROTONALITY_FEASIBILITY.md).*

## Summary for the presentation

- **Question:** can continuous pitch from original audio teach a model maqam intonation better than our rule layer?
- **Taqāsīm audio does not exist publicly.** The one author recording we found is a different performance. In its
  audio, E and B sit about 45–60 ¢ low (pYIN and CREPE agree), while its MIDI writes them as plain keys: the half-flats
  were played but never written. We drafted a request for the recordings and the recording setup (it has not been
  sent). **No Taqāsīm cents model was trained** (pre-registered gate G8).
- **On real acoustic recordings (Cairo Congress 1932, 41 tracks, 30 performances, 11 artists, human-annotated tonics):**
  Rast segāh (III) sits **−47.0 ¢** [−52.3, −42.3] and Bayati segāh (II) **−46.9 ¢** [−51.5, −27.4] below the written
  key. The stable degrees stay within ±12 ¢ of 12-TET.
- **Method comparison on identical held-out notes (leave-one-artist-out):** 12-TET errs by 43 ¢ on half-flat notes.
  The **rule layer (20.4 ¢)**, a data-driven per-degree mean (20.0 ¢) and a context-aware ridge model (21.9 ¢) are
  statistically indistinguishable. A **neural multitask GRU with a cents head equals the per-degree mean
  (20.0 ¢; E − C 0.0 [−0.2, +0.2])**: it learned no usable melodic-context effect.
- **Recommendation:** keep the simple rule layer. Real recordings support its offsets (B beats 12-TET by 22.6 ¢,
  paired CI [−27.3, −18.2]). Data and context did not help on this corpus. **No integration**: there is nothing to
  integrate that beats what the studio already has.

## 1. Design

| Level | What it is | Fitted on |
|---|---|---|
| **A** | 12-TET, 0 ¢ | — |
| **B** | existing rule layer (`src/microtonal`, `PROVISIONAL_DIARMAQAR`): Rast III −46, VII −50, Bayati II −50 ¢ | theory (DiArMaqAr), fixed 2026-11-24 |
| **C** | statistical: median measured offset per (maqam, degree) | training artists only |
| **D** | context-aware: C + ridge regression on approach direction, departure direction, log duration (λ = 10, fixed a priori, not tuned) | training artists only |
| **E** | multitask GRU: next pitch class + duration bin + **masked Huber cents head** (δ = 20 ¢) predicting a correction to the training prior per (maqam, degree); cents weight chosen from {1, 4} on an inner held-out artist | training artists only |

- **Targets:** every stable half-flat note segment in the 41 annotated Cairo tracks (2,363 segments). A segment is a run of
  voiced frames within ±30 ¢ of its running median, at least 0.12 s long; its pitch is the median of the central 60%. This
  drops attack scoops, release glides and transitions. Vibrato wider than ±30 ¢ breaks a segment, so wide ornaments are
  not taken as static tuning.
- **Degree-level measurement** (for C at the group level, and for the corpus statistics): tonic-aligned 5 ¢ pitch-class
  histogram; each degree's position is the interior histogram peak inside a window that stops ≥ 40 ¢ short of adjacent
  degrees (`src/audio_microtonality/degrees.py`).
- **Folds:** leave-one-artist-out (11 artists). **Uncertainty:** bootstrap over performance groups (2,000 draws, seed 42),
  never over notes.
- **Gates** were fixed before any half-flat was measured: [configs/audio_microtonality/go_no_go_v1.json](../configs/audio_microtonality/go_no_go_v1.json).

## 2. Does audio contain microtonality? (corpus statistics)

![tonic-aligned histograms](figures/audio_microtonality/cairo_tonic_aligned_histograms.png)

| Degree (Cairo 1932) | groups / artists | reliable | median offset vs 12-TET key | 95% CI (groups) | IQR | by region |
|---|---|---:|---:|---|---|---|
| Rast I (control) | 13 / 8 | 100% | −2.2 | [−2.7, −1.0] | [−3, −1] | all within ±3 |
| Rast II (control) | 13 / 8 | 94% | +4.4 | [0.0, +8.5] | [0, +8] | Egypt +8, Tunisia −14 |
| **Rast III segāh** | **11 / 6** | 78% | **−47.0** | **[−52.3, −42.3]** | [−51, −43] | Egypt −47, Iraq −41 |
| Rast IV (control) | 13 / 8 | 94% | −2.3 | [−3.9, +2.3] | [−4, +2] | |
| Rast V (control) | 13 / 8 | 100% | +1.2 | [−2.7, +4.3] | [−3, +4] | Tunisia +19 |
| Rast VII awj | 7 / 4 | **39% (fails G5)** | −30.5 | [−41.4, −11.5] | [−37, −14] | exploratory only |
| Rast VII ʿajam (B♭) | 5 / 5 | 44% | +7.2 | [−17.0, +12.5] | | |
| Bayati I (control) | 16 / 8 | 96% | −2.7 | [−5.4, +2.2] | | |
| **Bayati II segāh** | **13 / 8** | 83% | **−46.9** | **[−51.5, −27.4]** | [−52, −27] | Egypt −46, Iraq −59 |
| Bayati III (control) | 14 / 7 | 87% | −5.6 | [−15.4, −0.3] | | |
| Bayati IV (control) | 16 / 8 | 96% | −12.4 | [−17.4, −4.0] | | |
| Bayati V (control) | 13 / 7 | 61% | −2.2 | [−9.7, +8.7] | | |

![degree offsets](figures/audio_microtonality/cairo_degree_offsets.png)

**Reading.** Gate G7 passes for Rast III and Bayati II: CIs exclude 0, magnitudes are ≈ 47 ¢, and the controls stay
within 15 ¢. The recordings contain genuine, large, consistent microtonal intonation, close to a quarter tone.
**Rast VII (awj) is unresolved**: only 39% of tracks show a measurable peak (awj is used briefly, mostly ascending), so
G5 fails. Its −30.5 ¢ is exploratory and does not justify changing the rule's −50 ¢. Bayati's wide CI comes from real
performer variation: two performances sit near 12-TET (+7, +14 ¢ in note segments; one of them a Turkish Mevlevi
performer).

**Measurement correction (disclosed).** The first run used symmetric ±90 ¢ windows for half-flats. For eight Bayati
tracks the argmax landed on the *shoulder of the F peak* (+71…+94 ¢ "offsets"), while note segments in the same tracks
gave −36…−63 ¢. The windows were then restricted to stop ≥ 40 ¢ short of adjacent degrees, and peaks must be interior
local maxima (unit test `test_neighbour_shoulder_is_not_a_peak`). The gates were not changed. Run 1 is kept in
`models/audio_microtonality/degree_study/summary_run1_symmetric_windows.json`. In run 1, Bayati II's median was −23.8 ¢
with CI [−49.8, +71.4] and failed G7. Rast III was −47.0 ¢ in both runs. The note-level comparison (§3) uses segment
windows that were never changed.

### Direction dependence (note segments, medians of performance-group medians)

| Degree | approached from below | approached from above |
|---|---|---|
| Rast III segāh | −40.9 ¢ [−56.1, −30.6] (11 groups) | −42.9 ¢ [−46.5, −36.7] (11) |
| Bayati II segāh | −44.6 ¢ [−47.5, +4.3] (10) | −43.2 ¢ [−47.7, −14.4] (13) |
| Rast VII | −36.9 ¢ (3 groups) | +4.3 ¢ (5 groups) |

No direction effect on segāh. Rast VII's apparent asymmetry (lower going up, near-natural coming down) matches the
awj/ʿajam theory but rests on 3–5 groups and is not a finding. In the Taqāsīm MIDI, the transcribers already encode this
direction as different keys (B vs B♭).

## 3. Tuning methods on identical held-out notes

Every method predicts the same 2,363 half-flat note segments of the held-out artist.

![note-level distributions](figures/audio_microtonality/cairo_note_level_distributions.png)

| Level | MAE (¢) [95% CI] | median AE | RMSE |
|---|---|---:|---:|
| A 12-TET | 43.0 [39.4, 45.9] | 45.6 | 46.5 |
| **B rule layer** | **20.4 [16.3, 26.0]** | 12.0 | 30.7 |
| C statistical | 20.0 [16.2, 24.9] | 13.0 | 29.0 |
| D context ridge | 21.9 [19.5, 25.3] | 17.2 | 28.6 |
| E GRU cents head | 20.0 [16.4, 25.2] | 13.3 | 28.8 |

**Paired differences (MAE, bootstrap over groups):** C − B **−0.4 [−1.2, +0.3]** (indistinguishable); D − C **+1.8
[−0.2, +3.8]** (context does not help, and may hurt); **E − C 0.0 [−0.2, +0.2]** and E − D −1.8 [−3.6, +0.1] (the
neural model adds nothing to the per-degree mean); B − A at the group level −26.7 [−36.9, −16.0].

![levels comparison](figures/audio_microtonality/levels_comparison.png)

| By degree (MAE ¢) | A | B | C | D | E | n |
|---|---:|---:|---:|---:|---:|---:|
| Rast III segāh | 43.4 | 17.8 | 17.8 | 18.3 | 17.8 | 935 |
| Rast VII awj | 33.6 | 33.3 | 28.5 | 28.4 | 28.7 | 258 |
| Bayati II segāh | 44.7 | 19.7 | 19.9 | 23.2 | 19.9 | 1,170 |

**By performer (MAE ¢; the held-out artist in each fold):** B, C and E are within about 1 ¢ of each other for most artists
(e.g. ʿAbduh al-Ḥāmūlī 14.2 / 14.0 / 14.1, n = 661). For the two performers who play segāh near 12-TET (Muhammad Awad
al-ʿArabī, Mustafa Fahreddin Dede), **A beats every tuned method** (24.5 vs B 44.2; 28.7 vs 38.6). No method recognises
an individual performer's intonation. Full table: `models/audio_microtonality/final_report.json`.

Per performance group (degree-level static offsets, 31 predictions from 24 groups): A 40.7, **B 14.0**, C 14.2;
C − B +0.3 [−2.7, +3.7].

**Why a ~20 ¢ floor remains:** performers differ from each other (Bayati groups range from −59 to +14 ¢), and individual
notes scatter around a performer's own centre. Neither a per-degree constant (B, C) nor melodic context (D) predicts a
held-out performer's personal intonation. That would need data from that performer, or a stated stylistic target.

## 4. Robustness, cost and limits of the comparison

- **Uncertain pitch estimates:** restricted to the 396 segments ≥ 0.3 s, MAE becomes A 44.1, B 15.4, C 15.2, D 16.9,
  E 15.4. The ranking is unchanged and every tuned method's error falls, as expected for cleaner targets.
- **Cost:** A and B need no data. C is a median. D fits in milliseconds. E took 22 fits (11 folds × 2 loss weights),
  323 s on a laptop CPU, with inference under 0.1 s per recording.
- **Matched vs different data:** every number in §2–§3 comes from a **different corpus** (1932 Cairo, mostly vocal with
  ensemble) from our Taqāsīm (recent Jordanian instrumentalists, likely keyboard/sampler-recorded). They say what real
  performers did, not what Rami and Johnny intended. **No matched-data comparison was possible.**
- **Autoregressive generation:** not evaluated. No learned tuning beat the rule layer, so nothing would change what
  the studio plays, and the melodic-quality metrics (maqam fit, motion, rare notes, repetition, distance to human) are
  unaffected by construction (tuning never changes notes).
- **No cross-entropy comparisons** were made across representations.

## 5. Level E: neural cents head (cross-corpus)

Configuration `configs/audio_microtonality/neural_pilot.json`: 1-layer GRU (hidden 32, embeddings 16/8/4), dropout 0.2,
AdamW 3e-3, chunks of 64 events, ≤ 40 epochs with patience 6 on inner-validation cents MAE, Huber δ = 20 ¢, loss
= CE(next pitch class) + 0.5·CE(duration bin) + w·Huber/100. The cents head outputs a **correction to the
training-set median** for the note's (maqam, written pitch class). w ∈ {1, 4} was chosen per fold on an inner
held-out artist (w = 1 in 5 folds, 4 in 6). Seed 42. `last.pt`/`best.pt` per fold and fit in
`models/audio_microtonality/neural/neural_pilot/folds/`.

**Result:** MAE 20.0 ¢ [16.4, 25.2], identical to C (E − C 0.0 [−0.2, +0.2]). Predictions vary by only 1.9–6.9 ¢ (SD)
around the prior, so the network found no melodic-context signal that generalises to a new performer. This agrees with D.

**Run 1 (discarded, disclosed).** The first pilot predicted absolute cents starting from 0. Its held-out predictions
averaged −21 to −26 ¢ while every training median was about −45 ¢: the output never reached the target scale in the
available optimiser steps, so its MAE (26.9 ¢, E − C +6.9 [2.6, 10.1]) measured an optimisation failure, not the
value of context. A unit test (`test_cents_head_learns_offset_and_resumes`) reproduced the failure on synthetic data.
The head was then re-parameterised as prior + correction, the same design as D. No other setting changed. Run 1's
outputs are kept in `models/audio_microtonality/neural/neural_pilot_run1_unscaled_head/`.

**Large configuration (`neural_large.json`): not run.** The pre-registered rule required the pilot to beat C with a
paired CI below 0. It ties C exactly, so the simpler model is recommended.

## 6. Blinded listening set (prepared, not yet rated)

`python -m src.audio_microtonality.listening` writes `models/audio_microtonality/listening/share/` (6 WAVs: 2 melodies ×
A 12-TET / B rule / C Cairo-measured, random codes, instructions). The private key and per-note verification are kept
separately. Same notes, rhythm, CC0 guitar timbre and shared gain; only static cents differ; no vibrato. B and C differ
by 1–3 ¢ on segāh (below a typical just-noticeable difference) and by 19.5 ¢ on Rast VII. **No claim about perceived
authenticity is made without ratings.** D and E were not rendered because neither beat C.

## 7. Integration decision

**Not integrated.** The rule layer that is already in the studio matches the empirical evidence as well as anything
learned here. The pre-registered simplicity rule therefore keeps B. LSTM v1, the default settings, the studio and all
exports are unchanged. If the author supplies the Taqāsīm tuning presets, they replace the provisional table *inside
the existing layer* (one dictionary), with no retraining.

## 8. Limitations and failure analysis

1. **Main blocker:** no audio for the dataset we actually model.
2. Tonic estimation from histograms failed (≤ 63% within 25 ¢), so the larger commercial oud set (24 Rast, 17 Bayati)
   could not be used. Annotating tonics by hand (about 2 hours for 41 recordings) would unlock it.
3. Corpus mismatch: 1932, mostly vocal, mainly Egyptian. Contemporary Levantine practice may differ.
4. Histogram peaks are dwell-weighted pitch, not note-level medians. Both views agree on segāh (−47 vs −41…−45 ¢ from segments).
5. Run-1 measurement error (F shoulder) caught and corrected; disclosed in §2.
6. Rast VII (awj) is too sparse to measure reliably.
7. The stimulus finding (E/B 45–60 ¢ low in the audio, plain keys in the MIDI) comes from one recording with an unlabelled
   maqam, and tracker coverage there stays below gate G2. Whether its sound was a sampler or acoustic is unresolved.
8. D's λ and E's architecture were not tuned beyond the stated inner-validation choice. A better-tuned context model
   might gain a few cents. The 20 ¢ floor is dominated by between-performer variation, which context features cannot see.
9. E's first run underfit its output scale (§5). Caught by diagnosis and a unit test, fixed, and both runs reported.

## 9. Files

| Path | What |
|---|---|
| `src/audio_microtonality/pitch.py` | Hz↔MIDI↔cents, reference estimation, pYIN/CREPE wrappers, octave-error repair, stable note pitch |
| `src/audio_microtonality/align.py` | chroma DTW, alignment quality vs chance |
| `src/audio_microtonality/matched.py` | cached extraction, matched audio↔MIDI pipeline, gates G1–G3, contour figures |
| `src/audio_microtonality/degrees.py` | degree-level histogram measurement |
| `src/audio_microtonality/degree_study.py` | corpus statistics, levels A–D, direction, figures |
| `src/audio_microtonality/neural.py` | level E (multitask GRU, masked Huber, resumable, early stopping) |
| `src/audio_microtonality/report.py` | gate decision, A–E comparison on identical notes |
| `src/audio_microtonality/listening.py` | blinded A/B/C set |
| `src/audio_microtonality/sources.py` | provenance, test seal, safe unpickler |
| `configs/audio_microtonality/` | gates, pilot and large neural configurations |
| `notebooks/09_colab_audio_microtonality.ipynb` | Colab pipeline (resumable via Drive) |
| `tests/test_audio_microtonality.py` | unit and integration tests |
| `models/audio_microtonality/` | private outputs (git-ignored) |
