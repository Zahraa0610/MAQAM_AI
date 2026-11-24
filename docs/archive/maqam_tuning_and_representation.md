# Maqam, tonic, microtones and duration representation (Phase 2)

All numbers below come from the frozen `taqasim_v1` training split or the frozen
validation split. Nothing here reinterprets the training data.

## 1. How Rast and Bayati are represented

- Each note token stores `pitch - tonic reference`, with the fixed references
  **Rast = C4 (MIDI 60)** and **Bayati = D4 (MIDI 62)** (Notebook 04).
- The maqam is not inferred from notes. It comes from the archive folder label and is
  given to the LSTM as a learned embedding. The n-gram has one model per maqam.
- Pitches are ordinary 12-tone MIDI keys. The vocabulary keeps 45 relative offsets
  (−15 … +33) that occur at least 5 times in training; rarer offsets become `UNK`.

## 2. Where the half-flat degrees went

Share of training notes by pitch class, relative to the tonic reference:

| Maqam | +1 | +2 | +3 | +4 | +10 | +11 |
|---|---:|---:|---:|---:|---:|---:|
| Rast on C | 0.0% | 15.3% | **1.3%** | **14.3%** | 5.3% | 6.4% |
| Bayati on D | **1.7%** | **12.6%** | 15.8% | 1.9% | 12.1% | 0.6% |

- **Rast:** E half-flat (the third) is written as **E natural (+4)**; E♭ (+3) is rare.
  The seventh occurs as both **B (+11)** and **B♭ (+10)**, which matches ascending vs
  descending practice, but the MIDI keys alone cannot say which B is a half-flat.
- **Bayati:** E half-flat (the second) is written as **E natural (+2)**; E♭ (+1) is rare.
- **Pitch bends:** 26 Johnny-group files contain non-zero pitch-bend messages, but the
  values are small and irregular (most common values 40–471 out of ±8192, i.e. roughly
  1–12 cents at a ±2-semitone range). They look expressive, not like a quarter-tone
  code. Tokenization ignores them; uploads with bends get a warning.

**Consequence:** the models learned *which written key* comes next, not intonation.
Playback in the studio and the listening package is 12-tone and labelled as such.

## 3. Tonic consistency

Notebook 04 tonic evidence for the 179 retained performances: 135
final-note-and-profile agreement, 24 profile only, 16 fourth/fifth ambiguity,
1 final-note only, **3 conflicts** (listed in `summary.json`). Nothing was
transposed in training.

For uploads (`src/inference.py`):

- The user chooses the tonic (default C for Rast, D for Bayati). Any other tonic is
  transposed into the model's reference and the continuation transposed back.
- The upload's pitch-class profile is compared with the training profile of the chosen
  maqam. A disagreement produces a warning. A fourth/fifth disagreement is recorded as
  a known ambiguity rather than a warning: in a validation Bayati-on-D file the profile
  preferred G.

## 4. Tuning layer (`src/tuning.py`)

- The only shipped profile is **12-TET**, which is exactly what the MIDI encodes.
- An expert-supplied profile (cents per maqam degree) is validated: known maqam,
  degree 0–11, |cents| < 100.
- Unreviewed profiles are **refused** unless `allow_unreviewed=True`, and then carry a
  warning. No cents values are invented in the code.
- `bend_value()` converts cents to MIDI pitch-bend at the GM ±2-semitone default, ready
  for an expert-reviewed profile.

### Questions for an Arabic music expert

1. In these recordings, which MIDI keys stand for half-flat degrees (Rast +4, +11;
   Bayati +2)? Are any E♭/E (Rast +3/+4) or B♭/B (+10/+11) occurrences genuinely
   distinct pitches?
2. What cents deviations should playback use for each half-flat degree, and do they
   change with register or melodic direction for these performers?
3. Is a fixed tonic (Rast C4, Bayati D4) right for all Rami and Johnny files, including
   the three Notebook 04 conflicts?
4. Do the small pitch-bend values in the 26 Johnny files carry intended microtonal
   information?

## 5. Duration reconstruction (`src/duration_study.py`, validation only)

Three decoders that see only tokens:

| Decoder | Event MAE | Note-duration Wasserstein-1 | KS | Long-note mean error | 32-event window MAE |
|---|---:|---:|---:|---:|---:|
| legacy bin centres | 0.0309 s | 0.0355 s | 0.187 | −0.914 s | 0.354 s |
| training medians (current) | 0.0290 s | 0.0318 s | 0.162 | −0.603 s | **0.305 s** |
| medians by next-event kind | 0.0287 s | **0.0285 s** | 0.162 | **−0.567 s** | 0.307 s |

- The context decoder slightly improves the note-duration distribution and long notes.
  Window timing doesn't improve, so the median decoder stays the default.
- 0.78% of validation notes are longer than the top edge (0.944 s, max 4.37 s). All of
  them share class `d8`, so no decoder can recover their individual lengths. Gaps of
  ≤ 0.2 s were merged into the preceding note during preprocessing and cannot be
  restored either.

### Proposed v2 representation (not implemented; would break v1 weights)

- **Durations:** 12 log-spaced note bins from p1 up to p99.9, plus two explicit long-note
  bins (≈1–2 s, >2 s). Rest bins at 0.2–0.45, 0.45–1.0 and a BREAK length class
  (1–2, 2–4, >4 s).
- **Articulation:** a 1-bit flag for whether a short gap was merged into the note
  (staccato vs legato), taken from the source onset/offset that is already stored.
- **Token layout:** factorized pitch and duration tokens (about 45 + 20 symbols) instead
  of the Cartesian product, which would grow to over 1,100 tokens with the extra bins.
  This doubles sequence length per note.
- **Process:** a new `taqasim_v2` preprocessing version and config directory with its
  own frozen manifests. It reuses the frozen split identities exactly and fits edges on
  training performances only.
- **Cost estimate:** about 1 day to implement and test the pipeline and adapters. Then
  retrain the n-gram (minutes) and the LSTM. v1 took ~120 s per epoch on this CPU
  without contention; factorized tokens roughly double the steps, so expect ~4 min per
  epoch and 1.5–3 hours to converge. All v1 checkpoints stay valid only for
  `taqasim_v1`.
