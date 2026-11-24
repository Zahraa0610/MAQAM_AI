# Maqam tuning: studio integration report

*2026-11-24. Integrates Option A from [MICROTONAL_SOLUTION_STUDY.md](MICROTONAL_SOLUTION_STUDY.md).
Nothing has been committed or pushed.*

## What changed

The studio now has an optional **Maqam tuning** switch, marked *experimental*. It is **off by
default**, so 12-TET remains the standard output. When it is on, the half-flat degrees are
lowered:

- **Rast** (reference tonic C): E by −46 ¢; B by −50 ¢ (only B, the degree used when ascending)
- **Bayati** (reference tonic D): E by −50 ¢

If the user chooses another tonic, the degrees move with it. For example, Rast on D lowers F♯
and C♯.

Each note gets a cents value added on top of its key. Keys, onsets, durations, velocities and
checkpoints are unchanged. A context guard leaves E/B at 12-TET when a modulation accidental
appears within 4 notes in the same phrase.

| Layer | Change |
|---|---|
| Backend: [src/inference.py](../src/inference.py) | Each timing view gains a `maqam_tuning` block. It holds per-note `cents` and short labels for the prompt and the continuation, and pitch-bend MIDI for the continuation alone and for prompt + continuation. The response also gains a `maqam_tuning_profile`, which states `status: experimental` and `reviewed_by_expert: false`. The cents come from `src/microtonal/maqam_tuning.annotate()` (reused as is), computed over prompt + continuation together so the guard sees across the boundary. **The existing 12-TET fields are unchanged:** byte-identical MIDI with no pitch bends. |
| MIDI writer: [src/microtonal/render.py](../src/microtonal/render.py) | Now writes in memory (`microtonal_midi_bytes`). The verifier accepts bytes. scipy is imported lazily, so the API needs no new dependency. Format: on every channel used, RPN 0 = ±2 semitones (CC101/100 = 0, CC6 = 2, CC38 = 0, then RPN null). Notes rotate over channels 0–3, and each `note_on` is preceded by its own pitch bend. |
| API schema: [app/backend/schemas.py](../app/backend/schemas.py) | Adds `MaqamTuning` and `maqam_tuning_profile`. The status limitation text now mentions the optional tuning ([service.py](../app/backend/service.py)). |
| Browser synth: [app/frontend/src/audio.ts](../app/frontend/src/audio.ts) | `SynthNote.cents` → `oscillator.detune`. The same voice is used for both versions, so playback and WAV export hear the tuning. |
| Studio: [App.tsx](../app/frontend/src/App.tsx), [tuning.ts](../app/frontend/src/tuning.ts), [components.tsx](../app/frontend/src/components.tsx), [styles.css](../app/frontend/src/styles.css) | Adds a tuning bar under the pace bar: the toggle, a count of adjusted and guarded notes, and a **Compare 12-tone → maqam** button. While tuning is on, the banner reads "Experimental tuning on" and lists the offsets with a not-expert-reviewed warning. In the piano roll, adjusted notes are drawn at their tuned height with a dark outline, and a dashed ghost stays at the written key. The legend and caption are updated. MIDI and WAV downloads follow the toggle, and the filename gets `_maqam-tuning`. Turning tuning off restores the exact 12-TET files. Existing layout and styles are kept. |
| Landing page | One sentence added: the experimental tuning can be switched on in the Studio. |

## Tests run (all passing)

| Suite | Result | What it covers for tuning |
|---|---|---|
| Backend API (`app/backend/.venv`, real LSTM checkpoint) | 20 / 20 | Tuned MIDI decoded independently: keys identical, cents error ≤ 0.004 ¢, explicit RPN on every channel. The 12-TET file has no bends and identical notes. Rast on C, Bayati on D, and Rast transposed to D (F♯ lowered, E not). |
| Frontend unit (vitest) | 27 / 27 | Helpers keep 12-TET untouched. The synth sets `detune` on both partials only for tuned notes. Offset labels are correct. |
| Browser end to end (Playwright, Chrome, real backend) | 10 / 10 | Default off. Banner shown. Adjusted notes drawn. Downloaded MIDI read with `@tonejs/midi`: bends only −46/−50, CC6 = 2 on every channel, same notes as 12-TET. **Downloaded WAVs measured:** the prompt's E is 43–49 ¢ lower, C moves under 0.5 ¢. A/B button works. Turning the toggle off gives back byte-identical 12-TET MIDI. |
| Microtonal prototype | 13 / 13 | Rules, guard, pitch-bend round trip, audible shift |
| Full research suite | 197 passed, 1 skipped | No regressions |

The browser tests ran against a separate backend and frontend on ports 8001/5174, using two
temporary config files that have since been deleted. Your running backend on :8000 was started
without `--reload`, so it is **still serving the old code. Restart it** to see the feature.

**Frozen data:** no Taqāsīm data, split or checkpoint was modified. Running the full research
suite rewrites `data/processed/maqam_v1/` (the old AMICOR export) through the pre-existing
reproducibility test `tests/test_preprocessing.py::LocalCorpusTests`. That test aborts if the
frozen test set differs from `configs/maqam_v1/test_freeze.json`, which was not modified, and
it passed. This behaviour predates this work.

## A/B comparison set (integrated path)

`models/microtonal_prototype/studio_ab/` holds one generation per maqam from the real studio
engine: default LSTM v1, default preset, seed 42, on frozen **validation** prompts. Each was
exported in both tunings from the same API response, with the same notes, timing, CC0 nylon
guitar and gain. Rebuild with `app/backend/.venv/Scripts/python.exe -m src.microtonal.studio_ab`.

| Folder | Adjusted notes (continuation) | Kept by guard | Continuation starts | Maqam half of the A/B file starts | Shift measured in audio |
|---|---:|---:|---:|---:|---:|
| `rast/` | 17 (7) | 0 | 12.9 s | 21.7 s | within 0.2 ¢ |
| `bayati/` | 22 (7) | 4 | 12.4 s | 19.3 s | within 0.06 ¢ |

Each folder contains `guitar_AB_12tet_then_maqam.wav`, `guitar_12tet.wav` with
`guitar_maqam_tuning.wav` (for blind comparison), and `12tet.mid` with `maqam_tuning.mid`.

## What remains uncertain

- **The offsets are provisional.** They are medians of 20th-century theoretical tuning systems
  (DiArMaqAr). They are not measurements of these performers and have **not been reviewed by an
  Arabic music expert**. Contemporary practice may place segāh higher.
- **The guard cannot detect modulations that use no foreign accidental.** For example, Rast to
  ʿAjam on C is written with the same keys, so its E's are still lowered.
- **Bayati's B natural** (6% of Bayati notes) stays at 12-TET; it may be a half-flat.
- **No oud sound.** Studio playback is the existing simple synth; the A/B files use a CC0 guitar.
  No legally reusable oud samples were found. The prototype's "oud-like" synthetic plucked
  string is not an oud and is not in the studio.
- **Exported MIDI players.** Players that ignore pitch bend or RPN 0 play the written 12-TET
  keys. Checked with `mido` and `@tonejs/midi` only, not with every DAW or hardware synth.
- **Rast/Bayati not yet heard by listeners.** No listener has compared the versions yet. Make
  tuning the default only after an A/B listening check approves it.

## How to test it in the studio

1. Restart the backend so it loads the new code:
   `.\app\backend\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000`.
   Keep the frontend running (`npm run dev` in `app/frontend`), or start it.
2. Open <http://127.0.0.1:5173/#/studio>, upload a Rast or Bayati MIDI, choose the maqam and
   tonic, and press **Generate**.
3. Below the piano roll, the **Maqam tuning** bar shows "Off: standard 12-tone playback and
   export". Press **Compare 12-tone → maqam** to hear the identical melody twice: 12-tone first,
   then tuned. The status line says which version is playing.
4. Tick **Maqam tuning**. Check that:
   - the banner turns to "Experimental tuning on" and lists the offsets;
   - adjusted notes jump slightly in the roll, with a dashed outline at the written key;
   - hovering a note shows its cents value;
   - the bar counts adjusted notes and notes kept at 12-tone.
5. Press play, or download **MIDI** or **WAV**. Files are named `…_maqam-tuning.mid/.wav`. Open
   the MIDI in a DAW to see pitch bends of −46/−50 ¢ (range ±2 semitones).
6. Untick the toggle to get the standard 12-TET output back.

To run the tests yourself:
- Backend: `.\app\backend\.venv\Scripts\python.exe -B -m unittest discover -s app/backend/tests`
- Frontend: `npm test` in `app/frontend`
- Browser: `npm run test:browser`, with both servers running on 8000/5173 and the restarted backend
