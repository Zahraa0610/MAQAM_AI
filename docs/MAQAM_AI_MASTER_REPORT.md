# MAQAM AI: master report

*Status on 2026-12-01. Presentation 2026-12-04; GitHub URL due that day at midnight.*
*Current summary: [FINAL_PROJECT_STATUS.md](FINAL_PROJECT_STATUS.md). Reviewer entry point: [REVIEWER_GUIDE.md](REVIEWER_GUIDE.md).*
*Team: Zahraa Jouny and Aya Al Daouk, EECE 490, American University of Beirut.*

> **Update 2026-12-02: final product decision.** The studio now shows two models: **MAQAM AI — LSTM** (LSTM v3 `v3_stretch_moderate_s42`, default) and **N-gram — Statistical baseline** (pitch × interval). LSTM v1, v2, `v3_main` and the pitch n-gram are hidden but still served by id; v1 is the internal fallback. v3 was **not** a candidate in the frozen final test benchmark, which remains a valid comparison of LSTM v1, v2 and the n-grams only. Evidence (validation only), limitations and the Bakarji listening package: [FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md). Sections below are kept as written on 2026-12-01.

This is the single authoritative description of MAQAM AI: what it does, how it is built,
what has been verified, what is still missing and how to reproduce it. It replaces the earlier
phase reports, which are kept unchanged in [archive/](archive/README.md). Every number here
comes from the validation split or from saved artifacts; **the frozen test set has never been
used.**

**Contents:**
- [A. Project overview](#a-project-overview)
- [B. System architecture](#b-system-architecture)
- [C. Dataset and models](#c-dataset-and-models)
- [D. Completed work](#d-completed-work)
- [E. Musical quality and limitations](#e-musical-quality-and-limitations)
- [F. Unfinished work](#f-unfinished-work)
- [G. Reproduction and setup](#g-reproduction-and-setup)
- [H. Plan to 4 December](#h-plan-to-4-december)

---

## A. Project overview

**MAQAM AI is a local co-composer for Arabic melody.** A musician uploads the start of a
melody as a MIDI file, says which maqam it is in, and the studio proposes one to four
continuations. Each continuation can be heard, compared, and downloaded as MIDI or WAV.

**Workflow:**
1. Upload one monophonic `.mid`/`.midi` file (at most 5 MB, at least 8 notes).
2. Choose the maqam and its tonic, the model, the temperature (0.5–1.3 in the studio), the
   length (16, 32, 48 or 64 events) and the number of threads (1–4).
3. The backend reads the melody with the same functions that built the training data. A
   trained model continues it, and the result is decoded back into timed notes.
4. The studio draws the melody and its continuation on a piano roll and plays them. MIDI and
   WAV downloads contain the melody followed by the continuation.

**Supported maqams and tonics:**
- **Rast and Bayati only.** The models learned Rast on C and Bayati on D.
- Any of the 12 tonics can be chosen: the melody is transposed to the learned tonic, continued,
  and transposed back.

**Current capabilities:**
- Six selectable models:
  - LSTM v1, the default;
  - LSTM v2;
  - two LSTM v3 checkpoints, labelled experimental;
  - the original n-gram baseline;
  - the pitch × interval n-gram, a new baseline (2026-12-01, [DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md)).
- Optional, experimental expressive vibrato derived from the training recordings' pitch bends, independent of the maqam tuning
  ([EXPRESSIVE_PITCH_BEND_STUDY.md](EXPRESSIVE_PITCH_BEND_STUDY.md)).
- Pace matching, on by default, so the continuation follows the tempo of the melody.
- Optional, experimental maqam tuning. When it is on, half-flat degrees are lowered with
  provisional offsets in playback, WAV and pitch-bend MIDI.
- Tonic suggestion: after upload, the studio grades all 12 tonics as supported, uncertain or conflicting. It
  pre-selects a non-default tonic only when the profile and the final note agree on it and both contradict
  C/D. It warns before generation when the chosen tonic conflicts, and it always flags fourth/fifth
  ambiguity. This is a statistical hint from the training pitch-class profile and the melody's final note (the Notebook 04 tonic-evidence cues), not a tonic detector.
- Every lossy step in reading the upload is reported to the user.

**Main limitations** (detail in §E):
- Prof. Joseph Bakarji (instructor, AI and music) reviewed and confirmed the output informally and noted that a bigger dataset would
  allow improvements ([EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md)). Preliminary musician survey (n = 2, 2026-12-03): 2/2 usable with minor editing, maqam
  authenticity 4.92/5, rhythm 4.00/5 ([MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md)); no blinded study with ≥ 3 raters yet.
- Characteristic Bayati notes fade over longer continuations.
- Fast ornaments and expressive timing are not modelled.
- Tuning offsets are provisional.
- Playback uses a simple synthesizer, not an oud.

---

## B. System architecture

```text
Browser (React + TypeScript, Vite)                     Python (FastAPI, CPU PyTorch)
┌───────────────────────────────────────┐   /api   ┌───────────────────────────────────────────┐
│ midi.ts     read + preview the upload  │ ───────▶ │ app/backend/main.py   routes, 422/503      │
│ App.tsx     studio state, controls     │  JSON +  │ app/backend/service.py  model registry     │
│ components  piano roll, woven graphics │  base64  │ src/inference.py  ContinuationService:     │
│ audio.ts    synth, playback, WAV       │   MIDI   │   validate → monophonic reduction → tonic  │
│ tuning.ts   cents for the synth        │ ◀─────── │   → tokens → generate → decode durations   │
└───────────────────────────────────────┘          │   → pace match → MIDI (+ tuned MIDI)       │
                                                    └───────────────────────────────────────────┘
```

### Frontend (`app/frontend/`)
- React 19, TypeScript and Vite, with Tailwind available. Fonts are bundled through Fontsource
  (SIL OFL), so no external service is contacted.
- **Pages:** a landing page and the studio, using hash routes.
- **Files:**
  - `midi.ts`: checks the file name and size and extracts notes with `@tonejs/midi`, for the
    preview only;
  - `api.ts`: the typed API client;
  - `App.tsx`: the controls, threads and download logic;
  - `components.tsx`: the piano roll (prompt in blue, continuation in copper, tuned notes
    drawn at their tuned height with a dashed outline at the written key).
- **Playback and WAV export** (`audio.ts`):
  - a deliberately simple plucked synth (two detuned partials, fast attack, exponential
    decay) on the Web Audio API;
  - WAV files are rendered offline in the browser (`OfflineAudioContext`, 44.1 kHz mono);
  - with tuning on, each note's cents are applied through the oscillators' `detune`.
- **A/B comparison:** plays the identical continuation in 12-tone and then tuned.

### Backend (`app/backend/`)
- **Framework:** FastAPI with Pydantic schemas.
- **Routes:**
  - `GET /api/health`
  - `GET /api/studio/status`: dataset, model availability and vocabulary checks
  - `GET /api/studio/options`: models, presets, limits
  - `POST /api/tonic`: tonic evidence for an upload (no generation)
  - `POST /api/continuations`
- **Errors:** 422 with a code for a rejected file or setting (`not_midi`, `not_monophonic`,
  `too_few_notes`, `pitch_range`, `maqam_required`, …); 503 if the engine cannot start.
- **Configuration:** `inference_config.json` lists the served models, the decoding presets and
  the pace-matching default. Editing it never changes weights.

### MIDI processing (`src/inference.py`, reusing `src/taqasim_preprocessing.py`)
1. Parse the file, drop percussion, require at least 8 notes.
2. Reduce it to one melodic line with the training rule: keep the longest note per 10 ms onset
   cluster and cut overlaps. **Reject** the file if more than 30% of the notes would be
   removed.
3. Grade the tonic with `assess_tonic()`, which reuses the training pitch-class profile, `best_transposition`
   and Notebook 04's `tonic_evidence`:
   - **supported:** profile and final note agree;
   - **conflict:** neither cue agrees, and the tonic is not a fourth/fifth of the profile's best fit;
   - **uncertain:** everything else, including fourth/fifth cases.

   Conflicts and fourth/fifth ambiguity become warnings that explain the effect on generation and tuning.
   A non-default tonic is transposed to C/D and back.
   - **Validation result** (frozen validation split, every melody in all 12 keys, no test data): the
     profile's best fit is the true tonic for only 50–70% of melodies.
   - **When both cues agree,** that tonic is right 70–85% of the time on phrases, and nearly all
     remaining errors are fourth/fifth confusions.
   - **The pre-selection rule** changes the tonic for 17–31% of melodies and is right 63–79% of the
     time when it does. For melodies actually in C/D, it moves away from the correct tonic in about 1%.
4. Tokenize with the frozen duration edges and pitch vocabulary. **Reject** the file if more
   than 20% of the pitches fall outside the vocabulary. Notes beyond the duration edges get a
   warning.
5. Return every lossy step as a warning: monophony, transposition, long or short notes,
   ignored pitch bends, fixed velocity.

### Model inference and generation
- **v1/v2 LSTM and the n-gram** share one decoder (`src/generation.py`), with:
  - temperature, top-p and an optional repetition penalty;
  - a register guard relative to the prompt;
  - EOS handling;
  - the grammar masks from Notebooks 05–06.

  With default settings it reproduces the Notebook 06 generations token for token.
- **v3** is served by `src/v3/serve.py` (`kind: "lstm_v3"`). It has its own vocabulary and
  tempo lock.
- **Studio preset `balanced`:** T = 1.0 with a ±12-semitone register guard. The exact
  Notebook 06 setting is preset `notebook06`.
- **Durations:**
  - v1/v2 tokens are decoded with training-set medians (`src/duration_decoder.py`);
  - v3 decodes its own 16 duration bins.
- **Pace matching** (`src/rhythm.py`):
  - one factor per melody, factor = prompt inter-onset interval ÷ continuation inter-onset
    interval, clipped to ÷2.5…×2.5;
  - applied after generation, so pitches and event order are unchanged;
  - the API returns both timings, so the studio switch needs no new generation.

### Microtonal tuning (`src/microtonal/`)
- **What it does:** `maqam_tuning.annotate()` gives each note a cents offset. Pitches and
  timing are never changed.
- **Provisional offsets** (medians of 20th-century theoretical systems compiled by
  DiArMaqAr):
  - Rast (reference C): E −46 ¢ and B −50 ¢. B is lowered only where the data uses B rather
    than B♭, which matches the ascending form.
  - Bayati (reference D): E −50 ¢.
  - With another tonic, the offsets move to the same scale degrees.
- **Context guard:** if a modulation accidental appears within 4 notes in the same phrase, the
  note keeps its 12-tone pitch.
- **Exports** (`render.py`):
  - The tuned MIDI sets the pitch-bend range explicitly to ±2 semitones on every channel
    (RPN 0).
  - Notes rotate over channels 0–3, and each note has its own pitch bend.
  - The 12-tone files stay byte-identical, with no pitch bends.
- **Labelling:** the API marks the profile `status: experimental`, `reviewed_by_expert: false`.
  Design and verification are in [MICROTONAL_SOLUTION_STUDY.md](MICROTONAL_SOLUTION_STUDY.md)
  and [MICROTONAL_INTEGRATION_REPORT.md](MICROTONAL_INTEGRATION_REPORT.md).

---

## C. Dataset and models

### Active dataset: Taqāsīm MIDI
- **Source:** [FadiGhawanmeh/TaqasimDataset](https://github.com/FadiGhawanmeh/TaqasimDataset),
  pinned to commit `95877b9`; archive SHA-256 `1fbe826a…d989c6`.
- **Citation:** Al-Ghawanmeh, Jensenius and Smaïli, EAMT 2023.
- **Permission:** the dataset author, Dr. Fadi Al-Ghawanmeh, recommended this dataset for our
  generation task and asked us to share our results (email to Zahraa Jouny, 28 October 2026), so
  **use in this project is approved by the author**. The repository has no explicit licence and the
  email does not cover redistribution, so the MIDI files and derived checkpoints stay private.
  *(Updated 2026-12-02; earlier versions of this report said permission was still to be confirmed.)*
- **Why this dataset:** it replaced the original AMICOR text corpus as the primary data, on
  Dr. Fadi Al-Ghawanmeh's advice. AMICOR work (Notebooks 01–02, frozen `maqam_v1`) is
  preserved but no longer used by the models.

**Preprocessing** (Notebook 04, `src/taqasim_preprocessing.py`, output `data/processed/taqasim_v1/`):

| Decision | Choice |
|---|---|
| Selection | Rast and Bayati performances: 179 retained (Rast 90, Bayati 89; dataset groups "Rami" 101, "Johnny" 78) |
| Monophony | Longest note per 10 ms onset cluster; overlaps cut; onsets and pitches never moved |
| Pitch | Semitones from a fixed tonic: Rast C4 = 60, Bayati D4 = 62; 45 offsets kept, rarer ones become `UNK` |
| Time | Seconds, no bars; `REST` for silences over 0.2 s, `<BREAK>` over 1.0 s; 8 log-spaced note-duration bins |
| Leakage | Duplicates excluded; performances sharing a long passage grouped and kept in training |
| Vocabulary | 374 tokens (pitch × duration, rests, breaks, specials) |

**Frozen splits:**
- **Size:** 139 / 20 / 20 performances (train / validation / test); 90,571 / 11,835 / 10,361
  next-token examples.
- **How the split was made:** one validation and one test performance per maqam × group ×
  instrument cell, seed 42.
- **Tasks:** 106 validation and 100 test continuation tasks (32-event prompts).
- **Where frozen:** membership and tasks are in `configs/taqasim_v1/` (`split_freeze.json`,
  `continuation_tasks.json`). Every preprocessing run fails if they differ, and `--init-freeze`
  refuses to overwrite them.
- **AMICOR:** the old experiment has its own freeze in `configs/maqam_v1/test_freeze.json`.

**v3 data** (`src/v3/build.py`, output `data/processed/taqasim_v3/`):
- Built from the frozen v1 export, with the same split identities.
- Contains training and validation only; test performances are never written.
- Excludes three Bayati training files whose tonic conflicts with the label
  (`configs/taqasim_v3/data_filter.json`; reversible).

### Models

| Model | What it is | Training | Validation result | In the website | Checkpoint |
|---|---|---|---|---|---|
| **n-gram** | Interpolated Kneser–Ney, order 4 (one-standard-error rule), one model per maqam | Notebook 05, `src/ngram.py` | 4.698 bits/event, perplexity 26.0, top-1 22.7% | Yes | `models/ngram_v1/` |
| **LSTM v1** | 64-d token + 8-d maqam embedding, 1 × 128 LSTM, 175,622 parameters, context ≤ 64 events | Notebook 06, CPU, AdamW, 16 epochs (best 15). One documented recovery after a timeout. | 4.142 bits/event, perplexity 17.65, top-1 23.6% | **Default** | `models/lstm_v1/best.pt` |
| **LSTM v2** (`lstm_v2_long`) | Same architecture and tokens; longer budget (≤ 40 epochs, patience 4) | `src/lstm_v2_training.py`, CPU, stopped at 30 (best 29) | 4.076 bits/event, perplexity 16.86, top-1 25.5% | Yes | `models/lstm_v2/lstm_v2_long/` |
| **pitch × interval n-gram** | Product of experts of the order-4 pitch n-gram and an order-4 signed-interval n-gram, both mapped to the 374-event space | `src/motion_study.py` (seconds) | 4.125 bits/event, pitch 1.833 bits/note, top-1 pitch 57.2% | Yes (new baseline) | `models/motion_ngram_v1/selection/models/` |
| `lstm_v2_h256` | Capacity ablation (hidden 256) | Paused after 2 epochs; resumable | none | No | `models/lstm_v2/lstm_v2_h256/` |
| **LSTM v3** (8 runs) | Separate pitch and duration tokens (87 tokens), 16 duration bins with legato/detached flag, 3 rest + 3 break lengths, causal tempo conditioning, time-stretch augmentation, maqam × group balanced sampling; 2 × 256 LSTM, 988,039 parameters | Notebook 07 on a Colab T4, early stopping on validation | pitch 1.766–1.809 bits/note vs v1 1.942 (below) | `v3_main`, `v3_stretch_moderate_s42` (experimental) | `models/v3/<run>/best.pt` |

v3 bits/event cannot be compared with v1/v2 bits/event, because the events carry different
information. The comparable number is **pitch bits per note** on the same validation notes.

**Round 1 (v3, 2026-11-23): main run and two ablations.**
- **`v3_main`** predicts pitch much better than v1 (1.771 vs 1.942 bits/note; Bayati 1.842 vs
  2.041).
- **Tempo:** it follows the prompt's tempo without post-hoc matching (correlation 0.40 at
  1×, against human 0.52 and v1 0.01).
- **Ablations:**
  - **Removing time-stretch augmentation (`v3_no_stretch`):** tempo following collapses
    (pace error 0.66 at 2× slower prompts) and pitch prediction worsens.
  - **Removing tempo conditioning (`v3_no_tempo`):** changes little.

**Round 2 (2026-11-23): five runs on a Colab T4, all validation-only.** The checks for this
round were written before the results (see [archive/PHASE4_PROGRESS.md](archive/PHASE4_PROGRESS.md)).

| Run | pitch bits/note | Bayati pitch bits | Late Bayati modulation share (events 25–32) | Pace error 2× | Pace corr. 2× | Pre-registered check |
|---|---:|---:|---:|---:|---:|---|
| v3_main | 1.7709 | 1.8424 | 3.7% | 0.261 | 0.31 | reference |
| v3_main_s43 | 1.7687 | 1.8586 | 4.0% | 0.262 | 0.34 | noise floor |
| v3_modulation_s42 / s43 | 1.8091 / 1.7977 | 1.904 / 1.899 | 3.7% / 5.1% | 0.246 / 0.271 | 0.41 / 0.31 | **FAIL** (worse pitch prediction) |
| v3_stretch_moderate_s42 / s43 | 1.7660 / 1.7738 | 1.859 / 1.878 | 7.5% / 4.7% | 0.254 / 0.250 | 0.37 / 0.32 | **PASS** |
| Human continuation | – | – | 14.0% | 0 | 0.52 | – |
| LSTM v1 + pace matching | 1.942 | 2.041 | 5.0% | 0.278 | 0.27 | – |

- **Most promising on paper: `v3_stretch_moderate_s42`.** This is a screening result, not a
  quality claim.
- **Seed noise:** differences between seeds in the generation statistics are larger than the
  pre-registered noise floor, so gaps of a few points are unproven.
- **Full tables:** `models/v3/comparison_round2/COMPARE.md` and `ROUND2_CHECKS.md` (private
  model folder).

**Website choice:**
- LSTM v1 stayed the default at that point (superseded on 2026-12-02: LSTM v3 is now the default).
- The two v3 checkpoints were made selectable as "experimental" on 2026-11-23 (commit
  `9c67491`), **before** any listening ratings. The pre-registered rule for making v3
  selectable ([v3_experiment.md](v3_experiment.md) §3B) has therefore not been applied yet.
- Changing the default needs ratings plus team approval.

---

## D. Completed work

All items below are implemented and covered by automated tests unless stated otherwise.

| Area | What is done | Evidence |
|---|---|---|
| Website and studio | Landing page and studio; upload, 1–4 threads, piano roll, playback, MIDI and WAV export; offline and error states; keyboard access; layouts checked at 1440/768/390/320 px | Playwright e2e (10 tests) |
| MIDI validation | Size, parse, ≥ 8 notes, monophonic reduction with a 30% rejection limit, tonic check, out-of-vocabulary limit, all lossy steps reported | `app/backend/tests/test_api.py`, `tests/test_phase2.py` |
| Tonic suggestion | `POST /api/tonic`; pre-selection only on agreeing evidence; prominent conflict warning with a one-click fix; fourth/fifth flagged; manual choice never overwritten | backend tests (7), `tonic.test.ts` (6), e2e tonic test |
| Melody generation | One shared decoder for n-gram/v1/v2, v3 serving, deterministic for a fixed seed, transposition in and out | `tests/test_phase2.py`, `tests/test_v3_serving.py` |
| Decoding study | 10 settings on all 106 validation tasks; T = 1 + register guard chosen; greedy and low temperature loop | `models/generation_study_v1`, [archive/phase2_report.md](archive/phase2_report.md) |
| Pace matching | Bounded per-melody tempo factor, on by default, both timings returned | `tests/test_rhythm.py`, `models/rhythm_study_v1` |
| Model selection | Five models in the studio menu from `inference_config.json` | backend tests |
| v3 representation and training | Factorized tokens, tempo conditioning, augmentation, resumable GPU training, safe import, Colab notebook | `tests/test_v3*.py` |
| Tuning experiments | Study of where the half-flats went (lost at transcription; key choice already encodes Rast's ascending/descending B); provisional offsets with context guard | [MICROTONAL_SOLUTION_STUDY.md](MICROTONAL_SOLUTION_STUDY.md), `tests/test_microtonal.py` |
| Microtonal playback | Opt-in studio toggle, banner, adjusted-note drawing, A/B button; tuned WAV measured 43–49 ¢ low on E and under 0.5 ¢ change on C | e2e test, `tuning.test.ts` |
| Pitch-bend MIDI export | Explicit ±2-semitone bend range per channel, bends decoded within 0.004 ¢, notes identical to 12-tone | backend tests, e2e test |
| Blind listening packages | Three packages, all with private answer keys and rating sheets; **no package ratings returned yet**; separate Google Forms survey (n = 2): [MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md) | see below |
| Direction / interval n-grams (2026-12-01) | Direction, signed-interval and product n-grams; order selection N = 1–6 (paired one-SE rule re-derives N = 4); generation comparison; product served in the studio | [DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md), `tests/test_motion_ngram.py` |
| Data-efficiency study (2026-12-01) | Nested leakage-group subsets 25–100%, n-grams × 5 draws, LSTM × 2 runs | [DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md) |
| Pitch-bend study and vibrato layer (2026-12-01) | Source bends are ornaments in 23/159 files; training-only vibrato profile; MIDI bend trajectories with read-back check; studio toggle and A/B; blinded four-condition package | [EXPRESSIVE_PITCH_BEND_STUDY.md](EXPRESSIVE_PITCH_BEND_STUDY.md), backend + browser tests |
| Temperature study (2026-11-29) | Jump histograms over 11 temperatures; acceptable band 1.0–1.1 | [figures/temperature_study/REPORT.md](figures/temperature_study/REPORT.md) |
| Audits (2026-12-01) | Data validity/leakage, memorization, maqam-label risk, 54-case end-to-end reliability with latency | [RESPONSIBLE_ML.md](RESPONSIBLE_ML.md), [RELIABILITY_TEST_REPORT.md](RELIABILITY_TEST_REPORT.md) |
| Final evaluation pipeline (2026-12-01) | Frozen manifest, test-split guard, provenance hashes; validated on validation; **test run awaits approval** | [FINAL_EVALUATION.md](FINAL_EVALUATION.md), `tests/test_final_evaluation.py` |
| Team handover | Model ZIP with SHA-256 manifest and a verifier; the setup was rehearsed in an empty folder on 2026-11-23 | `src/team_transfer.py`, `tests/test_team_transfer.py` |

**Listening packages:**
1. **Phase 2 expert package:**
   - 8 validation excerpts; versions: human, n-gram, v1, v1 + guard, v2;
   - private folder `models/listening_eval_v1/`.
2. **Round 1:**
   - 8 excerpts; versions: human, v1, v2, v3_main;
   - share `dist/MAQAM_AI_listening_test.zip`.
3. **Round 2:**
   - 8 excerpts; versions: human, v1, v3_main, v3_modulation_s42, v3_stretch_moderate_s42;
   - criteria: maqam character, melodic continuity, rhythmic coherence,
     creativity/usefulness, overall preference (primary);
   - share `dist/MAQAM_AI_listening_test_round2.zip`;
   - the answer key stays in `models/v3/listening_round2/package/`.
4. **Tuning A/B set:**
   - `models/microtonal_prototype/studio_ab/{rast,bayati}/`;
   - the same notes in 12-tone and tuned, CC0 guitar.

**Analysis tool:** `src/v3/listening_analysis.py` applies the pre-registered decision rules
once the sheets are returned:
- at least 3 raters, including an Arabic-music expert;
- paired Wilcoxon test on overall preference, reported overall and for Bayati.

---

## E. Musical quality and limitations

**No blinded listening study with ≥ 3 raters yet** (one informal instructor review: [EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md); a
two-musician survey: [MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md), which rated rhythm lowest and named sudden jumps). Everything below comes from symbolic statistics, and
none of it shows musical quality by itself.

### Melodic coherence and autoregressive drift
- **What happens:** every model generates one event at a time from its own previous output.
  Small deviations compound, so later events depend more on the model's own choices than on
  the user's melody.
- **Evidence:** v3 inherits the colour of the prompt and then drifts back toward the core
  scale. Longer continuations (48–64 events) drift more in register.
- **What reduces it:** the register guard limits extreme drift. A planned diagnosis (free-running
  vs teacher-forced, by position) and an exposure-bias fix such as scheduled sampling have
  **not started**.

### Characteristic Bayati notes fade
Bayati performers move into Hijaz and Saba colours (offsets +1, +4, +6, +11 from D).

| Share of these notes | Prompt | Events 1–8 | 9–16 | 17–24 | 25–32 |
|---|---:|---:|---:|---:|---:|
| Human continuation | 8.9% | 12.6% | 15.7% | 12.0% | 13.8% |
| v3_main | 8.9% | 8.5% | 5.3% | 4.5% | 3.7% |
| LSTM v1 | 8.9% | 6.0% | 5.5% | 4.8% | 5.1% |

- **The model knows these notes:** with teacher forcing, v3 predicts them at 7.1% against 8.1%
  actual.
- **They are lost in free generation:** this is exposure bias, not missing knowledge.
- **The data-side fix failed:** oversampling windows that contain these notes
  (`v3_modulation`) made prediction worse and did not reliably keep them.
- **Early "ends on tonic" numbers were an artefact:** they measured the last note of a fixed
  window. At true phrase endings v3 chooses the tonic about as often as the musicians (41.7% vs
  44.4%, small sample). See [archive/v3_bayati_investigation.md](archive/v3_bayati_investigation.md).

### Rhythm and ornament timing
- **v1/v2 duration limits:**
  - durations come from 8 bins;
  - every note longer than 0.94 s shares one bin (decoded at about 1 s);
  - gaps up to 0.2 s were merged into notes at preprocessing, so articulation is lost.
- **What v3 restores:** 16 bins up to 3.3 s, a legato/detached flag, and rest and break
  lengths.
- **Tempo:**
  - v1/v2 ignore the prompt's tempo (correlation ≈ 0). Pace matching corrects the overall
    tempo after generation, not phrasing.
  - v3 follows tempo itself (0.31–0.41 at 2× slower prompts).
- **Ornaments:**
  - the pitch bends in the source MIDI are ornaments (slides, vibrato) and are ignored;
  - fast ornament figures are only as good as the 10 ms monophonic reduction and the shortest
    duration bins allow;
  - velocity is fixed at 80, so there are no dynamics.

### Provisional microtonal tuning
- **Where the half-flats went:** the dataset writes half-flat degrees as ordinary 12-tone keys,
  so the models predict keys and the tuning layer adds cents afterwards.
- **The offsets are textbook values,** not measured from these performers and **not reviewed by
  an Arabic-music expert**. Contemporary practice may place these notes higher.
- **The context guard is limited:** it misses modulations that use no new accidental (for
  example Rast moving to ʿAjam on C).
- **Bayati's B:** B natural in Bayati stays at 12-tone.
- **Off by default:** the studio default stays 12-tone until listeners approve the tuning.

### Playback instrument
- **Studio:** a simple two-partial synth, clearly labelled "not an oud".
- **A/B and listening files:** the CC0 FreePats nylon guitar.
- **No oud:** no legally reusable oud sample set exists that we could verify. Also ruled out:
  - the RWC instrument database: 50 instruments, none of them an oud;
  - Harmonic Frontier Audio's oud set: commercial, in production, licence only;
  - CompMusic: performances only, CC BY-NC-ND.
  - Searches of Freesound, Wikimedia Commons, Internet Archive and the free SFZ/SF2 catalogues
    found one CC0-labelled pack that was converted from Yamaha Motif keyboard samples (rejected,
    because its provenance is not genuine).
  - The only other CC0 notes are three (G2, A2, C3), far from the studio's range (MIDI 52–88).
- **Workaround:** the tuned MIDI can be played with any oud instrument the user owns.

### Why lower prediction loss is not better music
- **LSTM v2:** it predicts held-out notes better than v1 (perplexity 16.86 vs 17.65), but its
  generated continuations were **not** closer to human statistics. It is denser and uses rare
  notes even less, consistent with a sharper, safer distribution.
- **v3:** every run predicts pitch far better than v1, yet still fades Bayati colours during
  generation.
- **Why:** prediction loss is measured with teacher forcing, one step ahead from real music.
  Generation runs the model on its own output, which is where coherence is lost.
- **Consequence:** model choice is left to blind listening, not to loss.

---

## F. Unfinished work

One list, in priority order for the deadline. Status: **Completed**, **In progress**, **Not started**, **Blocked** (waiting on something outside our control).

| # | Task | Status | Notes |
|---:|---|---|---|
| 1 | Collect blind listening ratings (round 2, ≥ 3 raters including an Arabic-music expert) | **Not started**, package ready | `dist/MAQAM_AI_listening_test_round2.zip`. Ratings decide everything below. |
| 2 | Musician feedback turned into concrete changes | **Not started** | Ask for comments on maqam character, endings, rhythm and tuning alongside the ratings; change only what the feedback supports. |
| 3 | Validate microtonal tuning by ear | **Not started**, A/B set ready | `models/microtonal_prototype/studio_ab/`. Questions for the expert: offsets for Rast E/B and Bayati E; Bayati B; the three tonic-conflict files. |
| 4 | Final model and decoding selection | **Blocked** on 1 | Apply `src.v3.listening_analysis` rules. Default stays LSTM v1 until ratings plus team approval. |
| 5 | Final test-set evaluation (once) | **Completed 2026-12-01** (LSTM v1 − n-gram −0.260 [−0.340, −0.161]) | `src/final_evaluation.py` + `configs/final_evaluation/manifest_v1.json`; dry run on validation done ([FINAL_EVALUATION.md](FINAL_EVALUATION.md)). Both members must add their names to `approved_by`, then run once with `--confirm <manifest sha256>`. |
| 6 | Demo and submission preparation | **Done (4 Dec)** | Demo procedure, Q&A and backup plan in [archive/PRESENTATION_GUIDE.md](archive/PRESENTATION_GUIDE.md) (presentation delivered 4 Dec; slides in [presentation/](presentation/), demo video in [demonstration/](demonstration/README.md)); reviewer guide and rubric audit done; dataset use approved by the author (email, 28 Oct 2026; see [RESPONSIBLE_ML.md](RESPONSIBLE_ML.md)). |
| 7 | Improve musical coherence (drift) | **Completed, negative** | Scheduled-sampling fine-tuning vs a matched teacher-forcing control, two seeds (2026-11-26): pitch prediction improved (−0.022 bits/note) but Bayati colour still fades in free generation; C − B +0.7 pp [−1.2, +2.3] (s42), +1.6 pp (s43); one Rast register non-regression failed. Pre-registered verdict: not supported. Details: [v3_scheduled_sampling.md](v3_scheduled_sampling.md) §11. The data-side fix (`v3_modulation`) also failed. |
| 8 | Rhythm and ornament improvements | **In progress** | Done: pace matching, v3 duration bins, articulation, tempo conditioning, data-derived vibrato (opt-in). Missing: glides (no consistent pattern in the data), dynamics, phrasing; verified by statistics only. |
| 9 | Licensed oud instrument | **Blocked** | No legitimate samples found. Path: record ~15–20 single oud notes across the range ourselves, then build a sampled instrument (about half a day). |
| 10 | `lstm_v2_h256` capacity ablation | **Not started** (paused at 2 epochs) | Low priority; resumable. |

**Completed** (for reference): website and studio, MIDI validation, generation with five models,
decoding study, pace matching, v3 rounds 1 and 2, Bayati investigation, microtonal study and
opt-in tuning, pitch-bend MIDI export, three blind listening packages, team handover,
repository cleanup (2026-11-24).

---

## G. Reproduction and setup

### 1. Code
```powershell
git clone https://github.com/Zahraa0610/MAQAM_AI.git C:\MAQAM_AI   # short path: AMICOR file names hit the 260-character limit
cd C:\MAQAM_AI
# later updates:
git switch main; git pull
```
Run every command from the repository root.

### 2. Private files (never committed)

| File | Where it comes from | Where it goes | Needed for |
|---|---|---|---|
| `MAQAM_AI_models_for_Aya.zip` (~44 MB) | Shared privately by Zahraa | Unzip in the repository root (paths inside start with `models/` and `data/processed/`) | All checkpoints: n-gram, LSTM v1/v2, eight v3 runs, vocabularies, validation results |
| v3 `last.pt` resume states | Google Drive `MyDrive/MAQAM_AI_v3/runs/<run>/last.pt` | `models/v3/<run>/` | Only to resume training; all runs finished by early stopping, so normally not needed |
| Colab bundle | `python -m src.v3.package_colab` → `dist/maqam_v3_colab_bundle.zip` | Google Drive `MyDrive/MAQAM_AI_v3/` | New v3 training runs |
| Listening answer keys | `models/listening_eval_v1/`, `models/v3/**/PRIVATE_answer_key.json` | Stay with Zahraa | Analysing ratings |
| Tuning A/B set and prototype examples (`models/microtonal_prototype/`, ~80 MB) | Shared privately as a ZIP, or rebuilt with `python -m src.microtonal.build_examples` and `python -m src.microtonal.studio_ab` (need the checkpoints and the guitar bank) | `models/microtonal_prototype/` | Listening to the tuning comparison; the WAVs in `prototypes/microtonal/index.html` |
| CC0 guitar bank | [FreePats Spanish Classical Guitar](https://freepats.zenvoid.org/Guitar/acoustic-guitar.html) | `models/playback_diagnostics/sound_library/` | Rebuilding guitar WAVs only |

The raw dataset is downloaded from its public source (step 3).

### 3. Data
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt scipy
New-Item -ItemType Directory -Force data/raw/taqasim
.\.venv\Scripts\python.exe -c "import urllib.request, src.taqasim as T; urllib.request.urlretrieve(T.ARCHIVE_URL, 'data/raw/taqasim/taqasim_midi.zip')"
.\.venv\Scripts\python.exe -m src.taqasim_preprocessing      # verifies the frozen manifests; never use --init-freeze
.\.venv\Scripts\python.exe -m src.v3.build                   # train + validation only
.\.venv\Scripts\python.exe -m src.team_transfer verify --output MAQAM_AI_models_for_Aya.zip   # second number must be "none"
Expand-Archive MAQAM_AI_models_for_Aya.zip -DestinationPath . -Force
```
- **Optional AMICOR experiment:** needs 7-Zip with RAR support. Run Notebook 01, then
  `python -m src.preprocessing`.
- **Without AMICOR,** the two `test_preprocessing` tests fail with "Raw data not found".

### 4. Website
```powershell
python -m venv app/backend/.venv
.\app\backend\.venv\Scripts\python.exe -m pip install -r app/backend/requirements-dev.txt
npm --prefix app/frontend ci                                                      # Node 20.19+ or 22.12+
.\app\backend\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --reload   # terminal 1
npm --prefix app/frontend run dev                                                 # terminal 2
```
- **Open** <http://127.0.0.1:5173/#/studio>. API documentation is at <http://127.0.0.1:8000/docs>.
- **After pulling new backend code,** restart the backend if it was started without
  `--reload`.
- **Check that port 8000 is free** first: an old server still holding the port keeps serving
  old code.

### 5. Training and evaluation

| Goal | Command |
|---|---|
| n-gram / LSTM v1 | Notebooks 05 / 06 (v1 can resume with `MAQAM_LSTM_RESUME=1`) |
| LSTM v2 | `python -m src.lstm_v2_training lstm_v2_long` (resumable; refuses to finish if protected inputs changed) |
| v3 on Colab | Upload the bundle to `MyDrive/MAQAM_AI_v3/`, run `notebooks/07_colab_training.ipynb` Steps 1–8 on a T4, then `python -m src.v3.import_runs dist/maqam_v3_round2_runs.zip` (never overwrites) |
| v3 locally | `python -m src.v3.train --data data/processed/taqasim_v3 --config configs/taqasim_v3/experiments/<cfg>.json --out models/v3/<new name>` |
| Evaluate a v3 run | `python -m src.v3.evaluate --checkpoint models/v3/<run>/best.pt` |
| v3 fine-tuning (scheduled sampling vs control) | `python -m src.v3.finetune --config configs/taqasim_v3/finetune/<run>.json`, or Notebook 08 on Colab; then `python -m src.v3.finetune_evaluate` and `python -m src.v3.finetune_listening` ([v3_scheduled_sampling.md](v3_scheduled_sampling.md) §8) |
| Compare runs | `python -m src.v3.compare --runs v3_main v3_main_s43 … --out models/v3/comparison_round2`, then `python -m src.v3.round2_checks` |
| Decoding / pace studies | `python -m src.generation_study`, `python -m src.rhythm_study` |
| Temperature study | `python -m src.temperature_study` |
| Direction / interval n-grams | `python -m src.motion_study select`, then `product`, then `generate --output models/motion_ngram_v1/generation_with_products` |
| Data efficiency | `python -m src.data_efficiency subsets`, `ngrams`, `train-lstm --fraction F --rep R` (8 runs), `lstm-score`, `report` |
| Pitch bends / vibrato | `python -m src.pitchbend_study`; listening package `python -m src.expression_listening` |
| Audits | `python -m src.validity_audit`, `python -m src.memorization_audit`, `python -m src.maqam_check_audit`, `python -m src.reliability_check` |
| Final evaluation | `python -m src.final_evaluation --split validation` (dry run); test only after approval ([FINAL_EVALUATION.md](FINAL_EVALUATION.md)) |
| Reviewer setup check | `python -m src.verify_setup` |
| Listening packages | `python -m src.v3.round2_listening --runs …`, then `python -m src.v3.share_listening --package … --output dist/…zip` |
| Analyse ratings | `python -m src.v3.listening_analysis --key <package>/PRIVATE_answer_key.json --ratings a.csv b.csv c.csv --candidate <run> --baseline lstm_v1` |
| Tuning A/B set | `.\app\backend\.venv\Scripts\python.exe -m src.microtonal.studio_ab` (needs the guitar bank) |

New experiments always get a new config name and a new `models/` folder.

### 6. Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests                           # research
.\app\backend\.venv\Scripts\python.exe -B -m unittest discover -s app/backend/tests  # API, real checkpoints
npm --prefix app/frontend test; npm --prefix app/frontend run build
npm --prefix app/frontend run test:browser                                           # both servers running; uses installed Chrome
```
- The research suite rewrites `data/processed/maqam_v1/` (the old AMICOR export) through
  `tests/test_preprocessing.py`. This is pre-existing behaviour: the test aborts if the frozen
  manifest differs.

### 7. Intentionally excluded from GitHub (`.gitignore`)
- `data/`: the dataset has no explicit licence; the author approved our use, not redistribution.
- `models/`: checkpoints, studies, listening answer keys and the microtonal prototype outputs
  (`models/microtonal_prototype/`, untracked on 2026-11-24).
- `dist/`: shareable ZIPs and the team model ZIP.
- Virtual environments, `node_modules`, build outputs, caches, `TRANSFER_MANIFEST_*.json` and
  returned rating sheets.

---

## H. Plan to 4 December

| Day | Work | Done when |
|---|---|---|
| **Tue 1** | Direction/interval n-grams, data-efficiency study, vibrato layer, audits, final-evaluation pipeline, reviewer docs (done) | committed on `aya/final-submission` |
| **Wed 2** | Team review of the new branch and the frozen manifest; send the listening packages (round 2 + expression A/B) to ≥ 3 listeners incl. an Arabic-music expert; one musician interview (rubric criterion 1); request dataset permission | PR reviewed; packages sent |
| **Thu 3** | If both approve: run the final test evaluation **once** and report it unchanged; record the demo video; rehearse twice | results in `models/final_evaluation_v1/test/` |
| **Fri 4** | Presentation 9:00–15:00; submit the GitHub URL by midnight | — |

**Not attempted:** oud sound; new LSTM training beyond the data-efficiency runs; making tuning or vibrato the default without listeners.
