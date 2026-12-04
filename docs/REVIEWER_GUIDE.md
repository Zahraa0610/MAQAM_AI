# Reviewer guide (first ten minutes)

*Updated 2026-12-04 (final submission: demo video, slides, limitations); 2026-12-03 (musician survey); 2026-12-02 (final product configuration). Criterion-by-criterion evidence: [EVIDENCE_INDEX.md](EVIDENCE_INDEX.md).*

**Representative inputs** (team-authored, not from the dataset, distinct from the melody in the demo video):
[rast_example.mid](examples/rast_example.mid) (24-note Rast phrase on C) and [bayati_example.mid](examples/bayati_example.mid)
(24-note Bayati phrase ending on D).

**Fastest route:** watch the [1:36 demo video](demonstration/MAQAM_AI_Demo.mp4) ([timestamps](demonstration/README.md)), then do §2 on the
[hosted studio](https://maqam-ai-d5qf.onrender.com/#/studio). No installation or private files are needed. Slides: [PDF](presentation/MAQAM_AI_Final_Presentation.pdf).

## 1. Who has the problem and what MAQAM AI lets them do

**The problem:** a composer or music student writing a melody in maqam **Rast** or **Bayati** gets stuck after the first phrase.
Today they would improvise variations by ear, consult a teacher or recordings, or use Western-centric tools that ignore maqam.

**What MAQAM AI does:**
- It takes the unfinished melody (MIDI) and proposes 1–4 continuations in the chosen maqam.
- The musician can hear, compare, edit and export them. It offers ideas; the musician decides.
- What we know and do not know about real users: [RUBRIC_EVIDENCE_MAP.md](RUBRIC_EVIDENCE_MAP.md), criterion 1.

**Models in the studio:**
- **MAQAM AI — LSTM:** Experimental LSTM V3 `v3_stretch_moderate_s42`, the default (final product model).
- **N-gram — Statistical baseline:** pitch × interval.
- **Kept but hidden:** LSTM v1 (internal fallback, the model evaluated on the frozen test set), LSTM v2, `v3_main` and the
  plain pitch n-gram. They can still be requested by id through the API, or shown with the previous configuration (§5).
- **v3 was chosen on validation evidence and was not part of the frozen test benchmark**
  ([FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md)).

**Start:**
- **Hosted:** open <https://maqam-ai-d5qf.onrender.com/#/studio>; **Studio readiness** should say **Generation available**.
- **Local:**
  1. Run `python -m src.verify_setup` (checks the environment and artifacts).
  2. Start the studio with the two commands in the [README](../README.md#installation-and-local-run).
  3. Open <http://127.0.0.1:5173/#/studio>.

## 2. One representative task, expected result and baseline

1. Upload [docs/examples/rast_example.mid](examples/rast_example.mid) (our own 24-note Rast phrase on C; not from the dataset).
2. The studio suggests tonic **C** ("profile and final note agree").
3. Keep maqam Rast, model **MAQAM AI — LSTM**, length 32 and 2 threads, then press **Generate continuations**. Pace matching
   starts off for this model, because it follows the melody's tempo itself.
4. **Expected:** two continuations of 32 events, drawn in copper after the blue prompt.
   - **Measured through the API on 2026-12-02** (10 seeds × 2 threads):
     - median 100% of notes on Rast's pitch classes (C D E F G A B♭ B), minimum 97%;
     - median range 10.5 semitones;
     - no note outside the ±12-semitone guard;
     - under 1 s per request on CPU.
   - "What changed" says that note lengths come from 16 learned duration classes and that playback uses 12-tone keys.
5. Play, A/B the experimental maqam tuning and vibrato, and download MIDI/WAV.
6. **Baseline:** choose **N-gram — Statistical baseline** and generate again. Under the same measurement:
   - median range 13 semitones;
   - median 97% of notes on Rast's pitch classes, but as low as 73% in some continuations;
   - simpler rhythm (8 duration classes, always legato, pace-matched afterwards).

## 3. One difficult case

**Setup:** upload [docs/examples/bayati_example.mid](examples/bayati_example.mid) but choose maqam **Rast**.

**What happens:**
- The studio still generates and only warns about the tonic ("notes point to Rast on B♭ (or D)").
- It **cannot verify the maqam label.** On 106 validation prompts, a swapped label received a strong conflict warning only 8 times.
- A candidate detector was 74.5% accurate and would false-alarm on 14–33% of correct labels, so it was not deployed
  ([RESPONSIBLE_ML.md §C](RESPONSIBLE_ML.md)).

**Second difficult case:** long Bayati continuations lose the Hijaz/Saba colours of the opening, in every model
([FINAL_MODEL_SELECTION_STUDY.md §4.1](FINAL_MODEL_SELECTION_STUDY.md)).

Other difficult inputs and refusals: [RELIABILITY_TEST_REPORT.md](RELIABILITY_TEST_REPORT.md).

## 4. Strongest findings and how to verify them

**A. Frozen test benchmark: LSTM v1 vs n-grams.** This is the finding with the strongest independence: decisions were frozen
before the test set was read once.

- **Claim:** LSTM v1's free continuations are closer to the human continuations than the n-gram baseline.
  - **Test set:** −0.260 [−0.340, −0.161].
  - **Validation:** 0.162 vs 0.478, difference −0.316 [−0.383, −0.234].
- **Better prediction ≠ better generation:** the pitch × interval n-gram predicts held-out pitches better than LSTM v1 (1.833 vs
  1.942 bits/note), yet its continuations are further from human ones.
- **Verify** (≈ 10 min CPU, needs the checkpoints):
  ```
  python -m src.final_evaluation --split validation --output models/final_evaluation_v1/reviewer_rerun
  ```
  - Compare `REPORT.md` with [FINAL_EVALUATION.md §3](FINAL_EVALUATION.md). Generation uses fixed per-task seeds, so distances
    should agree within ±0.005 and teacher-forced bits within ±0.0005.
  - The output records the git commit and the SHA-256 of every input; compare them with
    [REVIEWER_ARTIFACT_MANIFEST.json](REVIEWER_ARTIFACT_MANIFEST.json).

**B. Product model (validation only).**
- **Setup:** 106 validation prompts × 3 seeds × 64 events.
- **Overall:** v3 is closer to human continuations than v1 in rhythm (+0.558 [+0.435, +0.655] for v1). In pitch the gap is
  small overall and significant only for Bayati.
- **Why v3 sounds different:** an isolation test (v1 pitch + v3 rhythm) shows the difference is mostly rhythm and articulation.
- **Verify:**
  ```
  python -m src.final_selection.study full --specs configs/final_selection/full_validation.json --out rerun
  python -m src.final_selection.report models/final_selection_v1/rerun --reference v3_sm42 --stretches 1.0 2.0
  ```
  This takes about 25 min on CPU. The streams are seeded, so the numbers should match
  `models/final_selection_v1/full/REPORT.md` (private), up to floating-point differences across machines.

**Fast check** of the n-gram order (≈ 2 min, needs only the processed data):
- Command: `python -m src.motion_study select --output /tmp/sel`.
- Expected: pitch n-gram N = 4 at 4.6985 bits/event, interval N = 4 at 4.3758, direction N = 3 at 4.6623.
- This check was reproduced on 2026-12-02.

## 5. Access to private artifacts

**Why they are private:**
- The dataset author, Dr. Fadi Al-Ghawanmeh, recommended the Taqāsīm dataset for this project and approved our use of it
  (email, 28 October 2026).
- The repository has no explicit licence and redistribution was not discussed. Processed data and derived checkpoints are
  therefore **not** on GitHub.

**Lawful routes:**
- **Raw data:** download it yourself from the public repository (README step 1). Preprocessing rebuilds `data/processed` and fails
  if the frozen split manifests differ.
- **Checkpoints:** course staff (the instructor or a designated grader) can request them from the team. The team then shares the
  private model ZIP by a private, non-public link, or gives read access to the private artifacts repository used by the hosted
  studio. The checkpoints are for grading only and must not be redistributed. Check it with
  `python -m src.team_transfer verify --output <zip>` and `python -m src.verify_setup`. The product checkpoint
  `models/v3/v3_stretch_moderate_s42/best.pt` has SHA-256 `cdad1e3e…`.
- **Rebuild instead:**

  | Artifact | Command | Time |
  |---|---|---|
  | n-gram | Notebook 05 | seconds |
  | direction/interval n-grams | `python -m src.motion_study select` | 2 min |
  | vibrato profile | `python -m src.pitchbend_study` | — |
  | LSTM v1 | Notebook 06 | ~35 min CPU |
  | LSTM v2 | `python -m src.lstm_v2_training lstm_v2_long` | ~1 h CPU |
  | v3 | Notebook 07 | needs a GPU |

  Retrained LSTMs will differ slightly from the reviewed checkpoints.
- **Previous configuration** (v1 default, all six models visible): start the backend with
  `MAQAM_INFERENCE_CONFIG=inference_config.research_all_models.json`.

## 6. Known limitations

**Listening evidence:**
- Prof. Joseph Bakarji reviewed and confirmed earlier outputs informally ([EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md)).
- **Preliminary musician survey (2026-12-03):** two musicians (an oud player and a qanun player) rated one Rast and one Bayati prompt with three anonymous samples each: both said the continuations were **usable with minor editing (2/2)**; mean maqam authenticity 4.92/5, coherence 4.17, continuity 4.17, rhythm 4.00 (12 ratings each). Samples are not yet mapped to models, so these are not v3-specific scores ([MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md)).
  Verify the arithmetic with `python docs/user_evidence/verify_survey.py`.
- The pre-registered blinded study (≥ 3 raters including an Arabic-music expert, verified answer key) is not complete.

**Models:**
- The product model v3 has validation evidence only; the frozen test set evaluated v1, v2 and the n-grams.
- No direct paired comparison of v3 vs the pitch × interval n-gram has been run.

**Music:**
- 12-tone keys only: half-flats were lost at transcription, so tuning and vibrato are experimental and not expert-reviewed.
- Bayati colour fades in free generation.
- Rast and Bayati only; monophonic MIDI.
- Playback is a simple synth, not an oud.

**Data:** data and checkpoints are private (use approved by the author; redistribution not covered).

**Frozen test evaluation:** completed once on 2026-12-01 ([FINAL_EVALUATION.md](FINAL_EVALUATION.md)).
