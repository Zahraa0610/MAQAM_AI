# Expressive pitch bends: what the data contains and the experimental vibrato layer

*Training + validation performances only; the 20 test files were never opened. Answers Prof. Bakarji's remark that "pitch bends
make generated melodies sound more like Arabic music". No listener has compared the renderings yet, so **no claim of greater
authenticity is made**.*

**Code:** [src/expression.py](../src/expression.py) (profile + planner), [src/pitchbend_study.py](../src/pitchbend_study.py)
(survey, validation check, four conditions), [src/microtonal/render.py](../src/microtonal/render.py) (`bend_events`,
`verify_trajectories`), [src/expression_listening.py](../src/expression_listening.py) (blinded package). Studio: API field
`expression`, `app/frontend/src/audio.ts` (detune automation), "Expressive vibrato" toggle. **Reproduce:** `python -m src.pitchbend_study`.

## 1. Four different things

| | What it is | In MAQAM AI |
|---|---|---|
| Static microtonal tuning | a scale degree sits between piano keys (Rast E ≈ −46 ¢) | existing opt-in tuning (`src/microtonal`), provisional offsets |
| Dynamic bends / slides | pitch moves *within* a note | studied here; glides **omitted** (no consistent pattern) |
| Vibrato / ornament | periodic movement around the pitch | **new opt-in vibrato layer** |
| Modulation-dependent tuning | the same key tuned differently after modulation | only the existing context guard |
| Timbre | the instrument | out of scope (simple synth) |

## 2. What the Taqāsīm MIDI actually contains (159 train + validation files)

![survey](figures/final/fig_pitchbend_survey.png)

- **Only 23 of 159 files contain any pitch bend, all from the "Johnny" group** (23 of 68 Johnny files; 0 of 91 "Rami" files).
  Johnny files declare a ±12-semitone bend range through RPN 0; Rami files declare none (GM default ±2). Bend-bearing files:
  violin 14, oud 4, qanun 3, nay 2; Rast 14, Bayati 9; train 20, validation 3.
- **The bends are ornaments, not static microtones.** On the half-flat degrees (Rast E and B, Bayati E) the bend at note onset is within
  ±5 ¢ of zero for **99.6%** of 753 notes. So the half-flats were already lost at transcription (as the microtonal study found); bends
  cannot recover them.
- **Ornament types** (4,240 training notes in bend-bearing files): vibrato 151 (3.6%), glide 70 (1.7%), static 3, none 4,016.
  By instrument: violin vibrato 5.4% / glide 3.0%; oud 2.0% / 0%; qanun 1.7% / 0.4%; nay 0.8% / 0.2%. Rast vibrato 4.3%, Bayati 2.6%.
- **Duration matters most:** vibrato on 0.0% of short notes (< 0.15 s), 11.0% of mid (0.15–0.40 s) and 26.3% of long notes (≥ 0.40 s).
  Phrase-final cells have too few notes (69) to estimate separately; the layer backs off to the duration class.
- **Vibrato shape (training medians):** 4.38 Hz, half peak-to-peak 72 ¢, starts at 29% of the note. The source vibrato is centred
  **+40 ¢ above** the written note, most likely a pitch-tracking artefact of the transcription; the layer uses a zero-mean sinusoid so
  it does not fight the static tuning.
- **Glides:** 43% upward, only 34% toward the next note → no consistent direction, so the layer **omits glides** rather than invent one.
- **Carry-over in the source:** a bend is still active at the next note's onset for 0.66% of notes.
- **Discarded by our preprocessing:** all pitch-bend trajectories (the upload warning already says so) and velocities. The layer does
  not try to restore an uploaded prompt's own bends (not reliably recoverable after monophonic reduction); the prompt plays as uploaded.

## 3. The layer (training statistics only)

For each continuation note: duration class + phrase-final flag → vibrato probability from the training cell (back-off to the duration
class when a cell has < 30 notes); a seeded draw (`Generator([seed, note index])`, seed = CRC of the notes) decides; vibrato needs at
least one full cycle (≥ 0.23 s), fades in over one cycle and uses the median rate, depth and onset delay. Total bend (static + vibrato)
is clamped to the ±2-semitone MIDI bend range. Keys, onsets, offsets and velocities never change.

![trajectory](figures/final/fig_rendered_trajectory.png)

**MIDI:** RPN 0 = ±2 semitones on every channel (unchanged), notes rotate over 4 channels, a pitchwheel at each onset sets the static
value, vibrato points follow strictly inside the note, and the bend is **reset to the static value at note-off** (no carry-over into
the release or the next note). `verify_trajectories` re-reads the file: 106 validation continuations → keys identical, every note
starts at its static value, maximum decoded error **0.012 ¢**. The default 12-TET export is unchanged (no pitchwheel messages; tested).

**Browser / WAV:** `scheduleVoice` sets `detune` at onset and linearly ramps through the same points, then back to the static value at
note-off; WAV export uses the same function in an `OfflineAudioContext`, so playback, WAV and MIDI share one trajectory.

**Studio controls:** "Maqam tuning" and "Expressive vibrato" are independent toggles (off by default) → four conditions: 12-tone,
static tuning, vibrato, tuning + vibrato. The A/B button plays the identical melody in 12-tone and then in the selected condition.
Downloads follow the selection (`_maqam-tuning`, `_vibrato` suffixes).

## 4. Validation check (3 held-out bend-bearing performances: taqasim:0474, 0660, 0671)

The layer is applied to the real notes of these performances and its trajectories are classified with the same rule as the data,
against two alternatives fixed in advance.

| Rendering | vibrato share | vibrato rate short / mid / long | mean abs. rate error by class | median Hz | median depth ¢ |
|---|---|---|---|---|---|
| actual performance | 3.4% | 0.0% / 10.4% / 12.8% | – | 4.76 | 75 |
| **expression layer** | 2.3% | 0.0% / 3.7% / 23.1% | **0.057** | 3.07* | 63 |
| vibrato on every note ≥ 0.15 s | 13.6% | 0.0% / 29.3% / 100% | 0.354 | 3.02* | 58 |
| no ornaments | 0% | 0 / 0 / 0 | 0.077 | – | – |

\*The classifier counts reversals inside the note, so the fade-in under-counts the rendered rate (the planner uses 4.38 Hz).

**Reading:** data-derived rates match held-out ornament frequency better than "no ornaments" and far better than indiscriminate
vibrato (6× smaller error). Remaining error: too little vibrato on mid-length notes (one-cycle minimum) and too much on long notes
(validation performers ornamented long notes less than training performers). Three validation files is a small sample.

## 5. Four conditions on generated melodies (LSTM v1, 106 validation continuations, 32 events)

| Condition | notes retuned | notes with vibrato | largest bend per file (mean ¢) |
|---|---|---|---|
| 12-TET | 0% | 0% | 0 |
| static tuning | 15.5% | 0% | 38 |
| vibrato | 0% | 1.4% | 22 |
| tuning + vibrato | 15.5% | 1.4% | 50 |

Generated continuations contain few long notes (v1 duration bins), so vibrato is rare (1.4% of notes) — the layer is deliberately
conservative: more ornamentation is not more authenticity.

## 6. Listening evaluation (prepared, not run)

`dist/MAQAM_AI_expression_listening/`: one Rast and one Bayati validation melody (prompt + LSTM v1 continuation), each rendered in the
four conditions with the studio synth timbre; random file codes; rating sheet (naturalness, expressiveness, maqam intonation 1–5,
rank within melody); instructions. Answer key: `models/expression_listening_v1/PRIVATE_answer_key.json` (never share). Suggested analysis:
Friedman test over the four conditions per rater, then paired Wilcoxon (tuning + vibrato vs 12-TET), with ≥ 3 raters including an
Arabic-music expert. **Status: externally blocked on listeners.**

## 7. Limitations

- Evidence comes from 20 training performances by one performer group, mostly violin; other instruments and the Rami group have no
  bend data. Applying violin-derived vibrato to every instrument is an assumption.
- Static offsets and vibrato settings are **experimental**, not reviewed by an Arabic-music expert, and off by default.
- Ornament timing is not conditioned on maqam degree or melodic context beyond duration (too little data).
