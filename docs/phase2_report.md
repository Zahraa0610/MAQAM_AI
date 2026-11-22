# MAQAM AI — Phase 2 report

Scope: generation and timing diagnostics, MIDI-to-model inference, a working studio,
targeted retraining, and an expert listening package. Everything here uses the
frozen `taqasim_v1` training and validation splits. **The frozen test set was not
used** for any metric, setting or selection.

## 0. Baseline preservation

- Starting point: branch `phase1-website-foundation` at `65170db`. Nothing was
  committed or pushed in this phase.
- Unchanged: `configs/taqasim_v1`, `data/processed/taqasim_v1`, `data/raw`,
  `models/lstm_v1`, `models/ngram_v1`, all earlier diagnostics folders, Notebooks
  01–06 and the frozen vocabulary.
  - `src/lstm_v2_training.py` fingerprints these inputs plus every file in
    `models/lstm_v1` before and after training, and refuses to finish if any byte
    changed.
- New experiments are written only to new, versioned, git-ignored folders:
  `models/generation_study_v1`, `models/duration_study_v1`, `models/lstm_v2/<run>`
  and `models/listening_eval_v1`.
- **Exact reproduction:** the new shared decoder (`src/generation.py`) with default
  settings reproduces the saved Notebook 06 LSTM and n-gram validation generations
  token for token. This is checked in `tests/test_phase2.py`.

## 1. Code changes

| File | Purpose |
|---|---|
| `src/generation.py` | One sampler for LSTM and n-gram: temperature/greedy, top-p, repetition penalty on recent note tokens, prompt-relative register guard, EOS handling. Notebook 05/06 grammar masks are kept. |
| `src/musical_metrics.py` | Reproducible symbolic diagnostics: leaps, loops, repetition, register drift, rests/BREAKs, training-profile pitch-class agreement, tonic endings, standardized distance to human references. |
| `src/generation_study.py` | Fixed-in-advance decoding comparison on all 106 validation tasks, ranked against human reference statistics with a performance-level bootstrap. |
| `src/duration_study.py` | Legacy vs median vs context-median duration decoders: timing error and note-duration distribution distance. |
| `src/lstm_v2_training.py` | Versioned retraining on unchanged tokens, plus one capacity ablation; protected-input check. |
| `src/tuning.py` | Isolated playback tuning layer. Only 12-TET is shipped; unreviewed profiles are refused; ambiguous degrees and expert questions are documented. |
| `src/inference.py` | Uploaded MIDI → monophonic reduction → frozen tokens (training functions) → generation → median duration decoding → notes + MIDI, with warnings. |
| `src/listening_package.py` | Anonymized expert listening package with a private answer key and a 1–5 rating sheet. |
| `app/backend/*` | `POST /api/continuations`, `GET /api/studio/options`, structured 422/503 errors, a lazily loaded engine, and an `inference_config.json` that defines models and presets. |
| `app/frontend/src/*` | Upload → generate → threads → piano roll → browser-synth playback → MIDI/WAV export. |
| Tests | `tests/test_phase2.py` (23), `app/backend/tests/test_api.py` (16), `src/audio.test.ts` (3), e2e rewritten (9). |

## 2. Generation study (Priority A)

`models/generation_study_v1/REPORT.md` holds the full tables.

- **Set-up:** v1 LSTM checkpoint; 106 frozen validation tasks from 20 performances;
  seeds 42 and 43; lengths 16, 32 and 64; the same prompts and per-task random
  streams for every condition. The study ran in 662 s on one CPU thread.
- **Ranking rule:** for each condition, the mean over 14 metrics of
  |condition mean − human mean| / human SD, using equal-performance means at 32
  events. Lower means closer to human-reference averages.

| Rank | Condition (32 events) | Distance | 95% bootstrap |
|---:|---|---:|---|
| 1 | LSTM T=1.0 + register guard ±12 | 0.197 | [0.140, 0.307] |
| 2 | LSTM T=1.0 (Notebook 06 protocol) | 0.199 | [0.148, 0.319] |
| 3 | LSTM T=0.9 | 0.205 | [0.170, 0.349] |
| 4 | LSTM T=1.0, repetition penalty 1.2 | 0.230 | [0.157, 0.346] |
| 5 | LSTM top-p 0.9 | 0.253 | [0.184, 0.396] |
| 6 | LSTM T0.9 + p0.95 + rep 1.1 + guard | 0.270 | [0.191, 0.434] |
| 7 | LSTM T0.9 + top-p 0.95 | 0.302 | [0.212, 0.492] |
| 8 | n-gram, same combined guard | 0.413 | [0.329, 0.526] |
| 9 | n-gram T=1.0 | 0.590 | [0.507, 0.725] |
| 10 | LSTM greedy | 1.711 | [1.531, 1.891] |

The ranking at 16 events is the same at the top (guard 0.193, T1.0 0.206) and the
same at the bottom (greedy 0.938).

What the numbers support:

- **Greedy decoding causes the worst repetition.** At 32 events it has 78.2% repeated
  pitch 4-grams and loops of about 12 repetitions; humans have 12.9% and 2.9.
- **Lower temperature and top-p make repetition worse, not better** (15–17% pitch
  4-grams, longer loops), and the continuations get denser.
- **No decoding setting is demonstrably better than plain sampling at T=1.0.** The top
  four intervals overlap heavily.
- **The website default is T=1.0 plus a ±12-semitone register guard.** It is
  statistically tied with T=1.0, but it reduces drift on long continuations (64
  events: |drift| 3.70 → 3.58, notes outside the prompt register 27.3% → 25.4%). The
  exact Notebook 06 setting stays available as preset `notebook06`.
- **Gaps that decoding does not close, under every LSTM setting:** fewer rests (≈2.5%
  vs 4.2%), fewer less-common pitch classes (≈4% vs 7.7% of notes in classes below 2%
  of the training profile), slightly denser and shorter continuations (≈6.6 vs 6.1
  notes/s; 5.0 vs 5.4 s for 32 events).
- **The n-gram leaves the prompt's register far more often** (39% of notes outside it,
  vs 19% for humans and 18% for the LSTM).
- **EOS:** when EOS is allowed after 8 events, the LSTM ends early in 1.4% of
  32-event and 5.7% of 64-event requests. Fixed-length generation masks EOS, as in
  Notebook 06.

These are symbolic proxies. **No condition is claimed to sound better** until expert
ratings come back (section 7).

## 3. Timing and representation (Priority A)

Full details are in `docs/maqam_tuning_and_representation.md`.

- **Window timing:** the training-median decoder (already opt-in from the playback
  study) stays the best for window timing (32-event MAE 0.305 s vs 0.354 s legacy).
- **Context alternative:** medians conditioned on the next event kind improve the
  note-duration distribution (Wasserstein 0.0285 vs 0.0318 s) and long notes (−0.567
  vs −0.603 s), but not window timing (0.307 s). It is not adopted.
- **Lost information:** notes longer than 0.944 s (0.78% of validation notes, up to
  4.37 s) all share `d8`, and gaps ≤ 0.2 s were merged into notes. **No decoder can
  restore either.** A versioned `taqasim_v2` representation is proposed and costed in
  that document. It was not implemented, because it would break v1 weights and doesn't
  fit the demo timeline.

## 4. Maqam and microtonal integrity

- Half-flat degrees are written as ordinary 12-tone keys in the data: Rast's E as
  **+4**, Bayati's E as **+2**. Rast's seventh appears as both B (+11) and B♭ (+10).
- Pitch-bend messages in 26 files are small and irregular; they are ignored and
  reported.
- Playback everywhere is 12-TET and labelled as such. `src/tuning.py` refuses
  unreviewed cents profiles. Four questions for an expert are listed in that document.

## 5. Retraining (Priority D)

**Why retrain:** the original LSTM stopped at its 16-epoch cap with validation loss
still falling (best epoch 15 of 16), so it never reached early stopping.

**Smallest informative experiment first:**

- `lstm_v2_long` keeps the identical architecture (175,622 parameters), vocabulary,
  splits and seed 42. Only the budget changes: up to 40 epochs, patience 4. The first 15
  epochs closely retrace v1's validation curve, which confirms reproducibility.
- It early-stopped after 30 epochs, with the best epoch at 29. Training took 7,658 s of
  wall time with other jobs sharing the CPU (~90–160 s per epoch without heavy
  contention), on 4 threads, torch 2.15.0+cpu, with deterministic algorithms.
- 131 protected input files, including every v1 checkpoint file, were unchanged after
  training.
- **Logs and checkpoints:** `models/lstm_v2/lstm_v2_long/{best.pt, history.json,
  training_state.pt, report.json, paired_comparison_vs_v1.json}` and
  `models/lstm_v2_long.log`.

| Validation, 11,835 targets | n-gram (order 4) | LSTM v1 | LSTM v2_long |
|---|---:|---:|---:|
| Perplexity | 25.96 | 17.65 | **16.86** |
| Cross-entropy (bits/event) | 4.698 | 4.142 | **4.076** |
| Top-1 accuracy | 22.74% | 23.63% | **25.45%** |
| Top-5 accuracy | 56.43% | 61.36% | **62.46%** |

- **Per performance:** v2 − v1 = −0.041 bits/event, paired bootstrap 95% CI [−0.073,
  −0.007], with 14 of 20 performances improving.
- **The gain is uneven:** Rami 4.006 → 3.916 bits; the smaller Johnny group is
  4.602 → 4.616 bits, i.e. slightly worse.

**Generation behaviour** (`models/generation_study_v2`, same tasks and seeds):

- v2's continuations are **not** closer to human statistics. With T1 + guard the
  distance is 0.217 [0.164, 0.353]; with T1.0 it is 0.234, against v1's 0.197 and 0.199.
  The intervals overlap.
- v2 is slightly denser (6.79 vs 6.60 notes/s) and uses less common pitch classes even
  less (3.5% vs 4.3%; humans 7.7%), consistent with a sharper, safer distribution.

**Decision:** LSTM v1 stays the primary checkpoint and the website default, because
the generation evidence doesn't support switching. v2 is offered in the studio as
"LSTM v2 (longer training)" and is included in the listening package, so expert
ratings can decide.

**Ablation:** `lstm_v2_h256` (hidden 256, dropout 0.3) was paused after 2 epochs (no
result) because of CPU contention. It resumes exactly from its saved optimizer/RNG
state.

## 6. Inference and the studio (Priorities B and C)

**`POST /api/continuations`** takes a base64 MIDI file, the maqam (required), and
optional model, preset, temperature, length (4–64), candidates (1–4), seed and tonic.
The engine:

1. Validates the file: header, parse, percussion removed, at least 8 notes.
2. Reduces it to one melodic line with the training rule (longest note per 10 ms onset
   cluster; overlaps cut). It **rejects** files where more than 30% of notes would be
   removed.
3. Checks the tonic against the training pitch-class profile. Fourth/fifth ambiguity is
   reported as a fact, not a warning. Non-default tonics are transposed in and back out.
4. Tokenizes with the frozen edges and pitch vocabulary. It rejects files with more
   than 20% out-of-range pitches and warns about notes beyond the duration edges.
5. Generates with the shared decoder; candidates are deterministic for a fixed seed.
6. Decodes durations with training medians and returns tokens, note events,
   statistics, continuation MIDI and prompt+continuation MIDI.
7. Returns every lossy step as a warning: monophony, transposition, long/short notes,
   pitch bends, 12-TET playback, fixed velocity.

**The studio** uploads, generates 1–4 threads, draws the selected thread in copper
after the prompt, plays the phrase or the thread with a simple browser synth (12-tone,
labelled; not an oud), and exports MIDI (from the API) or WAV (rendered in the browser).

## 7. Listening package (Priority E)

`models/listening_eval_v1/` (built with `src.listening_package`):

- **Excerpts:** 8 validation excerpts, the first two task IDs in each maqam × dataset
  group cell (fixed before rendering).
- **Systems:** human reference, n-gram T1, LSTM v1 T1, LSTM v1 T1 + guard (website
  default) and LSTM v2 T1 + guard: 5 per excerpt, 40 stimuli. 32 events, seed 42.
- **Rendering:** identical for every stimulus. Prompt and continuation are both
  decoded from tokens with the median decoder, so the human reference has the same
  timing quantization as the models; CC0 guitar, 150 ms release, −20 dBFS, 1 s pause.
- **Blinding:** labels are shuffled per excerpt. `PRIVATE_answer_key.json` must be
  removed before the folder goes to raters.
- **Rating sheet:** `rating_sheet.csv` asks for 1–5 ratings of continuity, maqam
  coherence, melodic/phrase quality, rhythmic naturalness and overall.

## 8. Tests

| Suite | Result |
|---|---|
| `python -m unittest discover -s tests` (93 existing + 23 Phase 2) | 116 passed |
| `app/backend/.venv/Scripts/python.exe -m unittest app.backend.tests.test_api` (real checkpoints, no mocks for success paths) | 16 passed |
| `npm --prefix app/frontend test` | 18 passed |
| `npm --prefix app/frontend run build` | passed |
| `npx playwright test` (live backend: upload → generate → threads → MIDI download; offline; rejection; responsive; textile) | 9 passed |

## 9. Remaining blockers and honest limits

- **No expert listening ratings yet.** Every claim about musical quality is pending
  section 7.
- **No quarter-tone playback:** it needs an expert-reviewed cents profile.
- **Duration information** (long notes, articulation) is lost at tokenization and needs
  the costed `taqasim_v2` representation.
- **The h256 capacity ablation was paused** after 2 epochs because of CPU contention.
  It resumes exactly with `python -m src.lstm_v2_training lstm_v2_h256`.
- **The final test-set evaluation has not been run.** It should be run once, after the
  settings above are frozen.
- **Not a performance:** generated music must not be presented as authentic Arabic
  performance without expert confirmation.

## 10. Commands (from the repository root, Windows PowerShell)

```powershell
# One-time website setup (the backend venv includes CPU PyTorch for inference)
python -m venv app/backend/.venv
.\app\backend\.venv\Scripts\python.exe -m pip install -r app/backend/requirements-dev.txt
npm --prefix app/frontend ci

# Demo: terminal 1 (API) and terminal 2 (website), then open http://127.0.0.1:5173/#/studio
.\app\backend\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
npm --prefix app/frontend run dev

# Research diagnostics (research environment: pip install -r requirements.txt)
python -m src.generation_study                       # ~11 min, writes models/generation_study_v1
python -m src.duration_study                         # writes models/duration_study_v1
python -m src.lstm_v2_training lstm_v2_long          # resumable; writes models/lstm_v2/lstm_v2_long
python -m src.listening_package --candidate lstm_v1 models/lstm_v1/best.pt T1_reg12 --candidate lstm_v2 models/lstm_v2/lstm_v2_long/best.pt T1_reg12   # new output dir if one exists

# Tests
python -m unittest discover -s tests
.\app\backend\.venv\Scripts\python.exe -m unittest app.backend.tests.test_api
npm --prefix app/frontend test
cd app/frontend; npx playwright test; cd ../..          # needs both servers running
```

## 11. Rhythmic continuity follow-up (pace matching)

Trigger: a Bayati test melody (22 notes, 10.2 s, 2.15 notes/s) produced continuations
up to 3.6x denser (31 notes in 4.0 s).

**Root cause: model behaviour, not decoding, units or display.**

- **The input is slower than any training data.** Training performances play 2.8–7.4
  notes/s (median 5.1). The test melody's 0.34 s notes tokenize correctly into classes
  d6/d8, which carry only 5.4% and 1.7% of training notes.
- **The models do not follow prompt pace.** Across validation tasks, the correlation
  between prompt and continuation notes/s is r ≈ 0.0 for LSTM v1 and v2, against
  r = 0.52 for the human continuations. Generated continuations run at about 6
  notes/s whatever the prompt.
- **Decoding and display were checked.** The piano roll draws the API's seconds, and an
  existing test confirms each candidate's duration equals the median decoder's sum.

**Validation study** (`src/rhythm_study.py`, `models/rhythm_study_v1`; 106 validation
tasks, seed 42, 32 events, website preset; no test data):

- Prompts were also re-encoded slowed by 1.5x, 2x and 2.5x to simulate slow uploads,
  with the human continuation slowed by the same factor. This is a controlled
  simulation, not new human data.
- *Log density error* = |log(generated notes/s ÷ human notes/s)|; 0 means the same pace
  as the human continuation.

| LSTM v1, 32 events | Prompt n/s | Human n/s | Original n/s | Original error | Matched n/s | Matched error |
|---|---:|---:|---:|---:|---:|---:|
| Real tempo | 5.76 | 6.06 | 6.78 | 0.328 | 6.25 | 0.291 |
| 1.5x slower | 3.84 | 4.04 | 6.38 | 0.516 | 4.26 | 0.278 |
| 2x slower | 2.88 | 3.03 | 5.85 | 0.675 | 3.17 | 0.278 |
| 2.5x slower | 2.30 | 2.42 | 6.18 | 0.952 | 2.87 | 0.323 |

- **v2 behaves similarly:** 0.711 → 0.280 at 2x.
- **Both maqams improve:** at 2x, Bayati 0.585 → 0.258 and Rast 0.765 → 0.298.
- **Rhythmic variety is kept:** within-phrase IOI coefficient of variation 0.51 vs
  human 0.53 at 2x.
- **No defects:** pitches and event order are identical by construction, with zero
  overlaps or non-positive notes.
- **The bound is chosen:** a strength of 0.5 under-corrects, and a ×3.0 cap is only
  marginally better than ×2.5 at the slowest setting (0.307 vs 0.323). The
  conservative strength 1.0 with a ×2.5 cap was selected.

**Correction** (`src/rhythm.py`):

- factor = clip(prompt IOI ÷ continuation IOI, ÷2.5, ×2.5), where IOI is the median
  inter-onset interval inside phrases (gaps above 1 s ignored), measured on the notes
  the model actually sees.
- Note and rest durations are multiplied by that factor; BREAKs keep their decoded
  length. Relative durations, pitches and event order are unchanged, and notes stay
  strictly sequential.
- It is a per-melody factor, not a fixed one, and never forces equal note lengths.

**Website:**

- Pace matching is **on by default**, with a "Match my melody's pace" switch under the
  piano roll.
- The API returns both timings for the same generated notes, so the switch changes
  playback, piano roll, MIDI and WAV export instantly without regenerating.
- The readout shows the melody's and the thread's notes/s and the applied factor. A
  warning appears when the ×2.5 limit is reached.
- `rhythm_match: false` in the API, or `rhythm_match.default` in
  `app/backend/inference_config.json`, restores the original timing.
- On the test melody with LSTM v2, the four threads moved from 3.2–8.3 to 1.8–3.3 notes/s.

**Limits:**

- This is a global tempo correction applied after generation. It does not teach the
  model the prompt's rhythm or phrasing: the model still chooses its own duration
  pattern, which is then slowed or sped up as a whole.
- Very slow melodies hit the ×2.5 cap and remain denser than the input.
- Pace similarity is a statistic, not evidence of better music. The listening package
  predates this change and uses original timing.
- A lasting fix needs training on (or augmenting with) slower material, or explicit
  tempo conditioning; that would be a new versioned experiment.

**Tests:** `tests/test_rhythm.py` (11) covers factor bounds, edge cases, identity at
factor 1, preserved pitches/order/relative durations, unchanged BREAKs, no overlaps, and
MIDI/duration consistency for both timings. There is also a backend toggle test and a
browser test of the switch. Totals: research 127, backend 17, frontend 18, browser 9,
all passing.
