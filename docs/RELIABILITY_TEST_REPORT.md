# End-to-end reliability test report

*Run on 2026-12-01 on the reviewed version (macOS, CPU only, Python 3.12, Node). Inputs are synthetic MIDI or frozen **validation**
prompts; no test-set data is used.*

## 0. Re-run on 2026-12-02 with the final configuration

*Windows 11 laptop, Intel CPU only, Python 3.13. Default model: **MAQAM AI — LSTM** (v3 `v3_stretch_moderate_s42`). Command:
`python -m src.reliability_check --output models/reliability_v2_final`. The script now reads the default model from the config
and counts v3 events (not tokens); results of 2026-12-01 below are unchanged.*

| Suite | Result |
|---|---|
| API end-to-end cases (28 ordinary incl. all 6 models × 2 maqams, 12 difficult, 12 invalid, repeated use, missing artifacts) | **54 / 54 as expected** |
| Repeated use: 20 identical requests | 1 distinct output; median 166 ms, max 390 ms |
| Missing checkpoints and processed data | health 200; generation disabled with 4 blockers; POST 503 |
| Backend tests (`app/backend/tests`) | 37 / 37 |
| Frontend unit tests / build | 36 / 36; build OK |
| Browser tests (live backend + Chrome) | 12 / 12 |

**CPU latency, whole request including MIDI, tuning and vibrato files (median of 3, ms):**

| model | 16 events × 1 | × 4 | 32 × 1 | × 4 | 48 × 1 | × 4 | 64 × 1 | × 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MAQAM AI — LSTM (v3, default) | 127 | 259 | 133 | 419 | 199 | 535 | 237 | 724 |
| N-gram — pitch × interval | 31 | 104 | 48 | 215 | 67 | 386 | 76 | 433 |
| LSTM v1 (hidden fallback) | 62 | 192 | 111 | 272 | 155 | 383 | 155 | 473 |

The largest request (64 events × 4 continuations) stays below 0.75 s on this laptop; no GPU is used at inference.

**Reproduce**
```
python -m src.reliability_check                  # 54 API cases + CPU latency -> models/reliability_v1/{REPORT.md,report.json}
python -m unittest discover -s tests             # research suite
python -B -m unittest discover -s app/backend/tests
npm --prefix app/frontend test; npm --prefix app/frontend run build
npm --prefix app/frontend run test:browser       # needs both servers running (app/README.md) and Chrome
```

## 1. Summary

| Suite | Result |
|---|---|
| API end-to-end cases (`src/reliability_check.py`, real models in-process) | **54 / 54 as expected** |
| Backend tests (`app/backend/tests`, real checkpoints) | 29 / 29 pass |
| Frontend unit tests (Vitest) | 36 / 36 pass; production build OK |
| Browser tests (Playwright, real backend + Chrome) | **12 / 12 pass** (1 initial failure fixed: see §5) |
| Research tests (`tests/`) | see [FINAL_PROJECT_STATUS.md](FINAL_PROJECT_STATUS.md) (2 AMICOR tests need optional raw data) |

Every success response is checked: number of continuations; event count = requested length; the returned MIDI parses and has exactly
as many notes as are displayed; pitches in 0–127 and offsets after onsets; tuned MIDI decodes back to the displayed cents; vibrato
MIDI decodes back to the planned trajectories (≤ 0.05 ¢).

## 2. Ordinary inputs (28 cases, all 200 and valid)

One Rast and one Bayati validation prompt (`taqasim:0202:cut00036`, `taqasim:0052:cut00063`) through **every served model** (LSTM v1, v2,
n-gram, pitch × interval n-gram, both v3), lengths 16/32/48/64, 4 continuations, half and double tempo, transposed +5 with the tonic
declared, temperature 0.5. Lossy steps are reported each time (duration classes, 12-tone keys, transposition, notes beyond the
duration edges).

## 3. Difficult inputs (12 cases)

| Case | Observed | Assessment |
|---|---|---|
| 8 notes (minimum) | generated | ok |
| sparse (2.5 s gaps) | generated; rests/breaks encoded | ok |
| long notes (3 s) | generated; "10 notes longer than 0.94 s share the longest class" | warning informative |
| very fast (60 ms) | generated | ok |
| one repeated note | generated; tonic check points to E | plausible caution |
| wide leaps | generated; tonic uncertain (fourth/fifth) | ok |
| uploaded pitch bends | generated; "Pitch-bend messages were ignored" | lossy step disclosed |
| wrong tonic (Rast on C declared D) | generated; "notes point to Rast on C, not the chosen D" + one-click fix in the UI | mitigation works for tonic |
| Bayati → Hijaz modulation | generated; **no modulation warning** | residual risk (no detector) |
| borderline polyphony (19%) | generated; "5 simultaneous notes were removed" | ok |
| 2 out-of-range pitches | generated; enter as "unknown pitch" with a warning | ok |
| Bayati phrase declared Rast | generated; only a tonic warning, **not a maqam warning** | residual risk, audited in [RESPONSIBLE_ML.md §C](RESPONSIBLE_ML.md) |

## 4. Invalid inputs and operational failures (14 cases)

| Case | Expected → observed |
|---|---|
| corrupted MIDI bytes | 422 `unreadable_midi` "could not be parsed" |
| not MIDI (text) | 422 `not_midi` |
| empty MIDI | 422 `no_notes` |
| 5 notes | 422 `too_few_notes` "At least 8 notes are needed" |
| > 5 MB | 422 `file_too_large` |
| chords (50% simultaneous) | 422 `not_monophonic` "21 of 42 notes would be removed" |
| mostly out-of-range | 422 `pitch_range` with the trained range |
| maqam "Hijaz", temperature 5, length 100, 9 continuations | 422 request validation |
| unknown model | 422 `unknown_model` |
| 20 identical requests | 1 distinct output; median 59 ms, max 79 ms (deterministic, stable) |
| checkpoints + processed data missing | `/api/health` 200; status lists 4 blockers and disables generation; POST → 503; the UI disables Generate (browser test "invalid files and offline API…") |

The expected codes for two cases (`unreadable_midi`, `no_notes`) were corrected to the API's documented names after the first run; the
behaviour (a clear 422 refusal) did not change. **Not implemented:** an explicit server-side request timeout; requests are bounded by
length ≤ 64 and ≤ 4 continuations (worst case below 0.5 s), and the browser can cancel a pending request.

## 5. Browser workflow (Playwright, 12 tests)

Landing → upload → real generation → playback controls → MIDI and WAV export; maqam tuning (audible detune measured in the exported WAV:
E 43–49 ¢ lower, C unchanged); **new: expressive vibrato** (off by default, identical notes and timing, pitch-bend automation in MIDI,
combined with tuning → `_maqam-tuning_vibrato.mid`); tonic suggestion and overrides; invalid files and offline API; server rejection
message; responsive layouts at 1440/768/390/320 px with keyboard access.

*Regression found and fixed:* the new vibrato bar first reused the `tuning-readout` class, which made the tuning test's locator
ambiguous (1 failure); it now has its own classes and all 12 tests pass.

## 6. CPU latency (supplementary deployment constraint)

Median of 3 whole requests (including MIDI, tuned MIDI and vibrato MIDI files), measured while four LSTM trainings shared the CPU:

| Model | 16 events | 32 | 48 | 64 | 64 events × 4 continuations |
|---|---|---|---|---|---|
| LSTM v1 | 42 ms | 77 | 122 | 224 | 501 ms |
| n-gram | 28 | 35 | 44 | 57 | 224 |
| pitch × interval n-gram | 32 | 61 | 65 | 89 | 394 |
| LSTM v3 | 34 | 63 | 66 | 89 | 434 |

Every configuration responds in **under 0.5 s on a laptop CPU**; the first request after start-up additionally loads the model (≈ 2 s).
