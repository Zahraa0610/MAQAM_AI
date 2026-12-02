# Presentation and defense guide (Friday 4 December: 10 min talk + 5 min questions)

## 1. Ten-minute storyline (suggested timing)

| Min | Slide | Content (with the number to say) |
|---|---|---|
| 0:00 | Problem | A composer is stuck after one phrase in Rast or Bayati. Western music AI works on the piano grid and ignores maqam. Our tool suggests continuations; the musician decides. |
| 1:00 | Why maqam is different | Half-flat degrees (Rast E ≈ −46 ¢), characteristic paths and modulation (Bayati's Hijaz/Saba colours), ornamentation. The dataset already wrote half-flats as piano keys. |
| 1:45 | Data | Taqāsīm MIDI: 179 Rast/Bayati performances, split 139/20/20 by performance with leakage groups; tokens = tonic-relative pitch × 8 duration bins + rests/breaks (374). Audit: no leakage. |
| 2:45 | Baseline | Kneser–Ney n-gram, N = 4 = 3 events of context, chosen by the one-SE rule (orders 4–6 within 0.003 bits). |
| 3:30 | Professor's question 1: direction n-grams | Direction alone: worse pitch prediction (+0.15 nats/note). Intervals: better prediction but the melody leaves the maqam (27% rare notes). Pitch × interval: best n-gram, beats LSTM v1 at *predicting* pitch (1.83 vs 1.94 bits/note), yet LSTM v1 still *generates* closer to humans (0.16 vs 0.35). |
| 5:00 | Model and sampling | LSTM v1 (175k parameters, 64-event memory); temperature 1.0–1.1 keeps jumps within human variation; low temperature loops (9.6 vs 2.9). |
| 5:45 | Constraint: scarce data | Learning curves: pitch × interval on 25% of the data matches the original n-gram on 100% (2.12 vs 2.14 pitch bits/note); rare notes suffer most (see data-efficiency figure). |
| 6:45 | Professor's question 2: pitch bends | Source bends exist in 23/159 files (one group, mostly violin) and are vibrato, not microtones (99.6% of half-flat notes start at 0 ¢). Data-derived vibrato layer, off by default, separate from tuning. |
| 7:30 | Demo | (§3) |
| 9:00 | Responsible ML + limits | Copies less than human continuations do; wrong maqam label undetectable (audit); Prof. Bakarji confirmed the output, bigger data would help (matches our learning curves); no blinded ratings yet; dataset use recommended and approved by its author (Dr. Al-Ghawanmeh), data and checkpoints kept private. |
| 9:40 | Recommendation | Idea generator for Rast/Bayati sketches, 16–32 events, LSTM v1, T = 1; edit and judge by ear; not a reference for intonation. |

Each team member: explain your own contribution, defend **one technical choice with evidence**, and say **what would change your
conclusion** (suggested: Aya — n-gram representation study / temperature / pitch bends; Zahraa — LSTM v1–v3, scheduled sampling, data
pipeline). Agree on the split before Friday.

## 2. Likely questions and short answers

- **Why an LSTM?** It remembers up to 64 events (register, phrase shape) where an n-gram sees 3; on validation its continuations are
  closest to the musicians' (0.162 vs 0.478 for the n-gram, paired CI excludes 0). A Transformer was not needed at this data size, and
  v2/v3 did not improve generation.
- **Why temperature outside an LLM?** Any model that outputs a probability distribution can be sampled; T rescales log-probabilities
  (p^(1/T)). Low T → safe, repetitive loops; high T → large leaps. We measured it: 1.0–1.1 is within human jump variation.
- **Temperature vs top-k/top-p?** Temperature reshapes the whole distribution; top-k/top-p truncate the tail (only the most probable
  tokens remain). Our decoding study found top-p 0.9 reduced leaps but increased repetition; studio uses T = 1 + register guard.
- **What is N?** N = 4: each event is predicted from the 3 previous events. Chosen as the smallest order within one paired bootstrap SE
  of the best (order 6); longer orders mostly back off because 38–85% of their contexts were never seen.
- **Why model direction?** Melodic contour is what musicians hear first, and direction is transposition-invariant, so sparse data is
  shared across registers. Result: direction alone is too coarse (it must guess the step size); intervals carry the useful information.
- **How is direction converted into notes?** P(note) = P(direction, duration | history) × P(pitch | direction, previous pitch, maqam),
  the second factor counted from training transitions and smoothed toward the maqam's interval-size distribution (β = 4); SAME repeats
  the pitch; impossible moves are removed and the rest renormalised.
- **Why might relative representations generalise better?** The same motif at different pitches becomes one pattern, so fewer examples
  are needed — confirmed for prediction (interval sharing on 25% of the data ≈ pitch n-gram on 100%), but without an absolute anchor generation drifts out of the maqam.
- **Why did scheduled sampling fail?** It improved teacher-forced pitch prediction slightly (−0.022 bits/note) but Bayati colour still
  faded in free generation; two seeds and a matched control; one Rast non-regression check failed → pre-registered verdict "not supported".
- **Better perplexity ≠ better music?** Perplexity is measured one step ahead from real music; generation runs on the model's own
  output, so small biases compound (exposure bias). v2 and the pitch × interval n-gram both predict better than v1 but do not generate closer to humans.
- **How do we avoid leakage?** Splits by performance and leakage group, frozen manifests with hashes, training-only statistics, and a
  direct audit (no group across splits; held-out passages no more similar to training than unrelated training performances).
- **How do we represent microtonality?** Models predict 12-tone keys (the dataset's transcription); optional static offsets (DiArMaqAr
  medians) are added at playback via pitch bend, with a context guard for modulation; experimental, not expert-reviewed.
- **Static tuning vs expressive bends?** Static = where a degree sits (constant per note); expressive = movement within a note (vibrato,
  slides). They add together; ours keep them separate and both are opt-in.
- **How do we know the model preserves the maqam?** Pitch-class distance to the maqam's training profile, rare-note share (LSTM v1 4.1%
  vs human 7.7%) and Bayati colour (6% vs 13.8% — a known failure). Ratings by an expert are still missing.
- **Evidence of usefulness?** Prof. Bakarji reviewed and confirmed the output, noting that a bigger dataset would help — consistent with our
  learning curves (no plateau at 100%). Beyond that, symbolic proxies only; blinded listening packages are ready but no ratings returned; this is
  our main open item.
- **How does limited data affect performance?** See the learning curves: n-gram pitch prediction worsens by 0.51 bits/note from 100% to
  25% of the data (2.14 → 2.65); rare notes worst (4.2 → 5.6 bits); interval sharing cuts the loss to 0.23–0.29 bits.
- **When should someone not use it?** Maqams other than Rast/Bayati, polyphonic input, as a reference for intonation or authentic
  practice, continuations much longer than 32 events without editing, or when the maqam label is uncertain.
- **What would change our conclusion?** Listener ratings preferring the n-gram or v3 over v1; a test-set result reversing the validation
  comparison; an expert rejecting the tuning offsets.

## 3. Demo procedure (validation examples only)

Files (git-ignored, private): `dist/demo/rast_validation_taqasim_0202_cut00036.mid`, `dist/demo/bayati_validation_taqasim_0052_cut00063.mid`
(frozen **validation** prompts; no test example was inspected), plus our own phrases `docs/examples/{rast,bayati}_example.mid`.

1. Start both servers 10 minutes before (README "Run the studio"); open the studio; generate once to warm up (first request loads the model).
2. Upload the Rast validation prompt → tonic suggestion C → LSTM v1, 32 events, 3 threads → play thread 1 → switch to thread 2.
3. Switch the model to **n-gram** → generate → point at the wider range. Then **pitch × interval** (new baseline).
4. Bayati prompt → LSTM v1 → **Compare 12-tone → maqam** (tuning A/B), then switch on **Expressive vibrato** and compare again.
5. Difficult case: Bayati example declared as Rast → only a tonic warning → "the system cannot verify the maqam; the musician decides".
6. Download MIDI and WAV.

**Backup plan:** record a 3-minute screen video of steps 2–6 the day before; keep the exported MIDI/WAV files and the figures
(`docs/figures/`) offline on the laptop; if the backend fails live, show the video and the reliability report.

## 4. Figures to use

`docs/figures/temperature_study/fig2_distance_vs_temperature.png`, `docs/figures/final/fig_order_selection.png`,
`docs/figures/final/fig_generation_intervals.png`, `docs/figures/final/fig_learning_curves.png`,
`docs/figures/final/fig_pitchbend_survey.png`, `docs/figures/final/fig_rendered_trajectory.png`.
