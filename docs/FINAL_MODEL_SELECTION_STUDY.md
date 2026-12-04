# Final model selection for the demonstration (2026-12-02)

**Decision:** the studio now shows two models.
- **MAQAM AI — LSTM** is the LSTM v3 checkpoint `v3_stretch_moderate_s42` and is the default.
- **N-gram — Statistical baseline** is the pitch × interval n-gram.

Every other model is still in the repository and is still served by the API by id, but is hidden from the menu. LSTM v1 is the internal emergency fallback.

**What this is, and what it is not:**
- It is a practical engineering decision, informed by validation results, our research history and preliminary
  listening preferences.
- **v3 was not one of the candidates in the frozen final test benchmark.** The one-time test run of 2026-12-01
  ([FINAL_EVALUATION.md](FINAL_EVALUATION.md)) compared LSTM v1, LSTM v2 and two n-grams, and remains a valid comparison
  of those models only.
- No test performance was read for anything in this document, and no historical result was changed.

Code: [src/final_selection/](../src/final_selection/). Pre-registered settings and rules:
[configs/final_selection/study_v1.json](../configs/final_selection/study_v1.json) (written before any result).
Private results: `models/final_selection_v1/` (screen, variants, full validation, listening keys).

---

## 1. Presentation summary (one slide)

- **v3 sounds different from v1 mostly because of rhythm and articulation, not pitch choice.** On the same 106
  validation prompts, the gap between v1 and v3 in rhythm statistics is large: distance to human +0.56 [+0.44, +0.66]
  for v1. In pitch statistics it is small overall (+0.09 [−0.02, +0.22]) and significant only for Bayati. v1 plays
  every note legato (3% detached transitions, against 26% for musicians and 23% for v3) from 8 duration classes.
  - **Hybrid test:** when v1 chooses the pitches but v3 chooses note lengths, rests and articulation, the rhythm
    statistics become v3's (figure below).
- **Combining v1 or an n-gram with v3 did not help.** It improved next-note prediction by 0.07–0.18 bits/note, but
  did not bring free generation closer to human continuations. This is the third time in this project that better
  prediction has not meant better generation.
- **Decoding:** T = 1.0 with no nucleus cut stays best. Lower temperature or top-p 0.95 caused loops.
- **v3 follows the user's tempo itself.** The old post-hoc pace matching made its timing slightly worse, so it is off
  by default for v3 and stays on for the n-gram.

![Why v3 differs](figures/final_selection/why_v3_differs.png)

## 2. Selected models

### MAQAM AI — LSTM = `models/v3/v3_stretch_moderate_s42/best.pt`

**Why this checkpoint** (four v3 checkpoints are compatible; all validation-only):
1. **Round 2 (2026-11-23):** it was the only run that passed the pre-registered checks with the best pitch prediction
   (1.766 bits/note, against 1.942 for v1). It kept the most late Bayati colour (7.5% vs 3.7% for `v3_main`). It was
   already selectable in the studio.
2. **This study:** the rule fixed in advance was to keep it unless another checkpoint is closer to human in pitch
   statistics with a 95% interval below 0.
   - **Stage 1** (53 prompts): none was.
   - **Full validation** (106 prompts × 3 seeds): `v3_main` vs `v3_stretch_moderate_s42` pitch distance −0.012
     [−0.073, +0.051], a tie.
   - **Honest caveat:** `v3_main` was closer to human in rhythm statistics at 1× (−0.14 [−0.19, −0.04]), but not with
     2×-slower prompts (+0.03 [−0.08, +0.11]). It kept less Bayati colour (4.6% vs 6.0%; not significant). It is a close
     alternative that remains hidden in the config.
3. **Engineering:** it uses the same serving path that has been in the studio since 2026-11-23, and it was covered by
   the existing tests before today.

### N-gram — Statistical baseline = pitch × interval n-gram (`models/motion_ngram_v1/selection/models`)

**Why the hybrid n-gram rather than the plain pitch n-gram:**
- On the frozen test benchmark, it is closer to human continuations than the plain pitch n-gram: 0.301 vs 0.406, with
  the same ranking on validation.
- It predicts pitch better (test 1.955 vs 2.245 bits/note), and it embodies the direction/interval study that
  Prof. Bakarji suggested ([DIRECTION_NGRAM_STUDY.md](DIRECTION_NGRAM_STUDY.md)).
- It remains clearly weaker than the LSTMs in generation, which is exactly what a baseline should show.

**Reproduction note:** its model files were missing on this laptop. They were refitted from the training split with the
documented command `python -m src.motion_study select`, which re-derived the same orders (N = 4, 4).

### Hidden but kept (not deleted)

| id | role |
|---|---|
| `lstm` | **LSTM v1, emergency fallback**; the frozen-test winner over the n-grams |
| `lstm_v2` | LSTM v2, longer training (research) |
| `v3_main` | v3 main run (close alternative) |
| `ngram` | plain pitch n-gram (test baseline) |

All other checkpoints, studies, notebooks and results are untouched.

## 3. Default settings (final)

| Setting | Value | Evidence |
|---|---|---|
| Model | MAQAM AI — LSTM (`v3_stretch_moderate_s42`) | §2 |
| Temperature | 1.0 (slider 0.5–1.3) | temperature study: acceptable band 1.0–1.1; T 0.9 and top-p 0.95 looped more (§4.2) |
| Register guard | ±12 semitones around the prompt | generation study v1 |
| Tempo | v3 tempo lock: the user's pace conditions the model | v3 round 1 |
| Pace matching | **off for the LSTM, on for the n-gram** (per-model default; the user can toggle) | §4.4 |
| Length / threads | 32 events / 3 threads | unchanged |
| Maqam tuning, vibrato | **off by default**, experimental toggles | not reviewed by an expert |

## 4. Evidence (validation only)

**Setup:**
- the 106 frozen validation prompts (32 events), 64-event continuations;
- seeds 42–44, the same random stream for every system;
- prompts at 1× and 2× slower.

**Metrics:**
- **Pitch distance:** the 14 symbolic statistics of the final evaluation.
- **Rhythm distance:** pace error, IOI variability, median note length, share of notes ≥ 1 s, share of detached notes,
  and distinct IOIs per 10 notes.
- Both are standardized distances to the human continuations.
- Δ values use paired bootstrap intervals over the 20 validation performances.
- Full tables: `models/final_selection_v1/full/REPORT.md`.

### 4.1 Main systems (64 events, prompts at 1×)

| System | pitch dist. | rhythm dist. | 4-gram rep. | loop | Bayati colour | detached | notes ≥ 1 s | pace error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Human | 0 | 0 | 17.5% | 3.37 | 15.1% | 25.8% | 0.6% | 0 |
| **LSTM v3 (selected)** | **0.123** | **0.884** | 18.5% | 3.58 | 6.0% | 22.6% | 0.8% | 0.21 |
| v3_main | 0.110 | 0.746 | 16.5% | 3.57 | 4.6% | 27.4% | 0.6% | 0.21 |
| LSTM v1 | 0.217 | 1.442 | 13.7% | 3.42 | 5.4% | 3.2% | 1.5% | 0.24 |

**v1 − v3 differences:**
- pitch +0.094 [−0.022, +0.217] (Bayati +0.146 [+0.011, +0.286]);
- rhythm +0.558 [+0.435, +0.655].

**With 2×-slower prompts:**
- v1 ignores the tempo (pace error 0.79 without matching);
- v3 follows it (0.25).

**Every model still fades the Bayati colours** (6% vs 15% for musicians). This is the known exposure-bias limitation;
it was not fixed.

### 4.2 Decoding screen (53 prompts, seed 42) — rejected

| v3 variant | Δ pitch vs T = 1.0 | Δ rhythm | why rejected |
|---|---|---|---|
| T = 1.0, top-p 0.95 | +0.125 [+0.025, +0.202] | +0.211 [+0.103, +0.351] | repetition 17% → 24%, longer loops |
| T = 0.9 | +0.142 [+0.021, +0.218] | +0.182 [+0.097, +0.307] | same |

### 4.3 Combining models — investigated, not adopted

**Design:**
- v3 leads and keeps its own note/rest/break decisions, durations and articulation.
- Only the pitch, given that a note follows, is combined with an auxiliary model's pitch distribution, after summing
  that model's joint pitch × duration probabilities over its duration classes (never raw logits across vocabularies).
- Each model is fed its own representation of the same events.
- Weight 0 reproduces v3 token for token (tested).
- Weight 1 is the melody–rhythm hybrid: v1 pitch, v3 rhythm.

**Teacher-forced pitch bits/note** (gate passed: both auxiliaries carry complementary information):

| | v3 alone | + v1, product w = 0.5 | + pitch × interval n-gram, product w = 0.5 |
|---|---:|---:|---:|
| bits/note | 1.763 | 1.689 | 1.579 |

**Free generation** (pre-registered rule: adopt only if pitch distance improves with CI < 0 and nothing regresses):

| System (full validation) | Δ pitch vs v3 | Δ rhythm vs v3 | Bayati colour |
|---|---|---|---|
| v3 + v1, mixture 0.25 | +0.013 [−0.043, +0.076] | +0.002 | 5.8% |
| v3 + n-gram, product 0.25 | +0.037 [−0.014, +0.069] | +0.031 | 4.1% |
| v1 pitch + v3 rhythm (hybrid) | +0.080 [−0.017, +0.170]; at 2×: **+0.359 [+0.211, +0.458]** | +0.031 | 5.2% |

**Screen only (53 prompts):**
- product 0.25 and 0.5 with v1;
- product 0.5 with the n-gram (Bayati +0.191 [+0.047, +0.323]).

None qualified.

**Conclusion:**
- The auxiliary models predict real notes better in combination, but in free generation they pull v3 toward safer,
  more common notes. That costs Bayati colour and gains nothing measurable.
- The hybrid fails badly with slow prompts, because v1 never saw slow durations.
- Combining adds complexity and roughly doubles latency for no demonstrated benefit, so the simpler v3 is kept.
- The study was completed on validation as planned; no listening test of the combinations was run.

### 4.4 Pace matching

**Mean pace error against the human continuation** (lower is better):

| | own timing, 1× | matched, 1× | own timing, 2× | matched, 2× |
|---|---:|---:|---:|---:|
| v3 (selected) | **0.246** | 0.295 | **0.253** | 0.267 |
| v1 | 0.280 | 0.281 | 0.791 | **0.295** |

**Decision:**
- Matching is needed for v1-style timing, which includes the n-gram.
- It slightly hurts v3, which already follows the tempo.
- Hence the per-model default (`rhythm_match_default` in the config).

### 4.5 Reranking (records from 2026-11-24, report run today)

The chunked generate-and-rerank study had generated its records but never been reported. Its own pre-registered rule
gives **FAIL for both v1 and v3**: repeated 4-grams rose from about 20% to 46% and phrase endings moved away from human
(rerank report: `models/rerank_study_v1/REPORT.md`, private model folder).

## 5. Technical verification (2026-12-02, laptop CPU, no GPU)

| Check | Result |
|---|---|
| Backend API tests (`app/backend/tests`, incl. new two-model menu, v3 default for both maqams with 3 threads, hidden v1 fallback, per-model pace default, config override) | **37/37 pass** |
| Research tests: v3 serving, microtonal, playback, rhythm, phase 2, v3, motion n-gram, final selection | **106 pass, 1 skipped** |
| Frontend unit tests (vitest) | **36/36 pass**; TypeScript build clean |
| Browser tests (Playwright, live backend + Vite): upload, generation, piano roll, playback, MIDI export, tonic, maqam tuning (audible detune, pitch-bend MIDI, A/B), vibrato, layouts | **12/12 pass** |
| End-to-end reliability (`python -m src.reliability_check --output models/reliability_v2_final`) | **54/54** with the v3 default |
| CPU latency (median, whole request) | v3: 32 events × 4 threads 0.42 s; 64 × 4 0.72 s ([RELIABILITY_TEST_REPORT.md §0](RELIABILITY_TEST_REPORT.md)) |
| Generated timelines | 0 overlaps, 0 non-positive notes in all 3,816 validation continuations per system |

**Fixed along the way:**
- **Export text bug:** the export line printed literal `{expressionOn ? …}` text (missing `$` in a template string).
- **Duration wording:** the API warning and the limitations said "8 duration classes" for every model; the wording
  is now model-specific.
- **Missing vibrato profile:** `models/pitchbend_v1/expression_profile.json` was missing locally, so the vibrato toggle
  was silently unavailable. It was refitted from the 20 bend-bearing training performances with
  `python -m src.pitchbend_study`, and reproduces the documented 4.38 Hz, 72 ¢, 29% onset.
  - **Caveat:** that script's later step needs n-gram generation records that are not on this laptop and stopped after
    writing the profile.

**Not run:** the full research suite (`tests/test_preprocessing.py` rewrites `data/processed/maqam_v1`, a known
pre-existing behaviour).

## 6. Application changes

| File | Change |
|---|---|
| `app/backend/inference_config.json` | Two visible models (v3 default, pitch × interval n-gram) with descriptions and per-model pace defaults; v1, v2, `v3_main` and the pitch n-gram marked `hidden` |
| `app/backend/inference_config.research_all_models.json` | The previous configuration (v1 default, six visible models), unchanged |
| `app/backend/service.py` | Hidden models are omitted from options and status but still served by id. API requests without `rhythm_match` use the model's `rhythm_match_default` (same as the studio). `MAQAM_INFERENCE_CONFIG` selects another config file. Limitation text updated |
| `src/inference.py` | Duration warning depends on the model kind |
| `app/frontend/src/App.tsx`, `api.ts` | Model description from the config; per-model pace default; no hard-coded "lstm"; product wording on the landing page and banner; export-text bug fixed; export suffix `_paced` when pace matching is on |
| tests | Updated for the new menu; new tests listed in §5 |
| `src/reliability_check.py`, `src/verify_setup.py`, `docs/REVIEWER_ARTIFACT_MANIFEST.json` | Default model read from the config, v3 events counted; `--output` folder; product checkpoint added to the manifest; line-ending-only and gzip-timestamp differences reported as such |

**Fallback (if v3 misbehaves during the demo):**
1. Stop the backend.
2. Restart it with the previous configuration:
   `$env:MAQAM_INFERENCE_CONFIG='inference_config.research_all_models.json'`, then the usual uvicorn command.
   LSTM v1 is then the default again, with all six models visible.

## 7. Listening package for Prof. Bakarji

`dist/MAQAM_AI_Bakarji_2026-12-03/` (answer keys in `models/final_selection_v1/listening/`):

1. **`1_blind_model_comparison/`**
   - 2 Rast + 2 Bayati validation prompts, fixed in advance: the first task per maqam × dataset group.
   - Three versions each, shuffled letters: human continuation, MAQAM AI — LSTM, N-gram.
   - 48 events, seed 42, same guitar samples, 12-tone, no vibrato, same loudness.
2. **`2_tuning_vibrato_AB/`**
   - The selected model's continuation of one Rast and one Bayati prompt.
   - Four conditions, shuffled: 12-tone, maqam tuning, vibrato, both. Notes are identical across conditions.
   - **How the examples were chosen:** a fixed rule picked, among validation prompts not used in folder 1, at the
     original pace and 2× slower, the example where the layers change the most notes. This makes the effect audible
     (both picks are at 2× slower pace).
   - Rast: 22 notes retuned, 4 with vibrato. Bayati: 9 retuned, 6 with vibrato.
   - **Finding:** at the fast pace typical of Taqāsīm, v3's notes are mostly shorter than one vibrato cycle
     (0.23 s), so vibrato touches only 0–2 notes per continuation. Its effect in the studio is subtle.
3. **`3_demo_curated/`**
   - **Unblinded, curated.** 8 validation prompts not used in folder 1. For each, one of 8 seeds was kept by a fixed
     automatic rule (no loops, register and repetition close to typical human values).
   - Given in 12-tone and with tuning + vibrato. Nobody listened before selecting, so replace weak ones.
4. **`4_optional_pitch_vs_rhythm/`**
   - Unblinded, different prompts from folder 1.
   - Versions: v1 / v1 pitch + v3 rhythm / v3, to hear the §1 finding.
5. **`EVALUATION_SHEET.md`** and **`ratings_template.csv`**
   - Ranking, then 1–5 scores for melodic coherence, maqam authenticity, rhythmic naturalness, expressiveness and
     overall preference, plus comments and the tuning questions.

**Recording the feedback:** fill in `ratings_template.csv` and add a dated section to
[EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md). Then reveal the letters with `models/final_selection_v1/listening/PRIVATE_answer_key.json`.

**Finalizing the decision:**
- If he prefers the LSTM over the n-gram and does not flag serious problems, keep this configuration.
- If he finds the LSTM clearly worse than the n-gram or musically unacceptable, use the fallback (§6).
- One expert's informal opinion supports a demonstration choice. It is not statistical evidence and not a test-set
  result.

## 8. Limitations and what still needs his feedback

**Limitations:**
- **Not on the frozen test benchmark:** v3 was never evaluated there. All v3 evidence is validation-only, and the
  validation set was also used to choose the v3 settings in round 2.
- **Fading Bayati colours:** characteristic Bayati colours (Hijaz/Saba notes) fade during long continuations in every
  model, including v3 (about 6% vs 15% for musicians). Scheduled sampling, modulation oversampling, reranking and
  model combination all failed to fix this.
- **Proxy metrics:** the statistics are symbolic proxies. A two-musician survey (2026-12-03) found continuations usable
  with minor editing ([MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md)), but its samples are not mapped to models, so it does not
  compare v3 with other models. The team's preference for v3 is informal and unblinded.
- **Unreviewed tuning and vibrato:** maqam tuning uses provisional textbook offsets, which matched the 1932 Cairo
  recordings within a few cents ([AUDIO_MICROTONALITY_EXPERIMENT.md](AUDIO_MICROTONALITY_EXPERIMENT.md)). Vibrato uses
  training-derived statistics. Neither has been reviewed by an Arabic-music expert.
- **Playback sound:** the instrument is a guitar sample set or a simple synth, not an oud.

**Questions for Prof. Bakarji:**
1. Is the LSTM preferable to the n-gram, and how does it compare with the musician?
2. Is the rhythm natural?
3. Do the Bayati colours fade?
4. Is the tuning (E/B placement) and vibrato appropriate?
5. Should the demonstration use tuning?

## 9. Research roadmap (presentation)

1. **Statistical n-gram:**
   - **Why first:** a transparent, data-efficient baseline that is quick to fit on about 170k events. It established
     the bar (4.70 bits/event, order 4 by a one-standard-error rule).
2. **LSTM v1:**
   - **Why next:** longer context than four notes, with maqam conditioning.
   - **Result:** 4.14 bits/event. On the frozen test set it generates closer to human continuations than the n-gram
     (−0.260 [−0.340, −0.161]).
3. **LSTM v2, longer training:**
   - **What it revealed:** better prediction (perplexity 16.86 vs 17.65) but no better generation. This was the first
     sign that loss is not music.
4. **v3, a new representation:**
   - **Why:** the audit showed problems that a bigger model would not fix:
     - v1 ignored tempo (r ≈ 0);
     - it capped long notes at about 1 s;
     - it merged all articulation into legato;
     - it lost rest lengths.
   - **What changed:** v3 factorizes pitch and duration, with 16 duration classes plus legato/detached articulation,
     3 rest and 3 break lengths, tempo conditioning and time-stretch augmentation.
   - **Result:** best pitch prediction (1.77 bits/note) and real tempo following.
   - **Today's analysis:** its musical difference is mostly rhythm and articulation.
5. **Direction, interval and hybrid n-grams** (Prof. Bakarji's suggestion):
   - **Finding:** modelling motion improves pitch prediction (pitch × interval, test 1.955 bits/note), yet its free
     continuations are further from human. A second case of prediction ≠ generation.
   - **Use now:** it is the retained baseline.
6. **Drift fixes that failed:**
   - Modulation oversampling, scheduled sampling, chunked reranking and model combination: each was measured against
     pre-registered rules, and each was reported as negative.
7. **Microtonality and expression:**
   - The dataset writes half-flats as 12-tone keys, so the models cannot learn them.
   - An opt-in tuning layer adds them, and real acoustic recordings (Cairo 1932) confirmed the offsets.
   - Pitch bends in the data are ornaments, which became an opt-in, data-derived vibrato (Prof. Bakarji: bends sound
     more Arabic).
8. **Why better prediction ≠ better generation:**
   - Teacher-forced loss scores one step ahead from real music.
   - Generation runs on the model's own output, where errors compound (exposure bias).
   - Safer, sharper distributions predict well but sound conservative.
9. **Final selection:**
   - Technical checks (tests, latency, valid MIDI), then validation statistics with performance-level intervals and
     guard rails, then listening.
   - **v3 is chosen as the product model;** v1 stays as the frozen-test-validated fallback, and the n-gram as the
     baseline.
