# Reviewer guide (first ten minutes)

## 1. Who has the problem and what MAQAM AI lets them do

A composer or music student writing a melody in maqam **Rast** or **Bayati** gets stuck after the first phrase. Today they would
improvise variations by ear, consult a teacher or recordings, or use Western-centric tools that ignore maqam. MAQAM AI takes the
unfinished melody (MIDI) and proposes 1–4 continuations in the chosen maqam that they can hear, compare, edit and export. It offers
ideas; the musician decides. (What we know and do not know about real users: [GRADING_RUBRIC_AUDIT.md](GRADING_RUBRIC_AUDIT.md), criterion 1.)

**Start:** `python -m src.verify_setup` (checks environment and artifacts), then the studio: two commands in the [README](../README.md#setup-≈-10-minutes-plus-downloads),
open <http://127.0.0.1:5173/#/studio>.

## 2. One representative task, expected result and baseline

1. Upload [docs/examples/rast_example.mid](examples/rast_example.mid) (our own 24-note Rast phrase on C; not from the dataset).
2. The studio suggests tonic **C** ("profile and final note agree"). Keep maqam Rast, model **LSTM v1**, length 32, 2 threads.
   Press **Generate continuations**.
3. **Expected:** two continuations of 32 events drawn in copper after the blue prompt, staying mostly on Rast's notes (C D E F G A B,
   B♭ in descent) within about an octave of the prompt; "What changed" lists that durations use 8 classes and that playback uses
   12-tone keys. Play, A/B the experimental maqam tuning and vibrato, download MIDI/WAV.
4. **Baseline:** choose the model **n-gram** (original, N = 4) and generate again. Typical difference (measured on 106 validation tasks):
   wider range (17.8 vs 13.5 semitones) and statistics further from the musicians' own continuations (distance 0.478 vs 0.162).
   The new **pitch × interval n-gram** lies in between (0.349).

## 3. One difficult case

Upload [docs/examples/bayati_example.mid](examples/bayati_example.mid) but choose maqam **Rast**. The studio still generates and only
warns about the tonic ("notes point to Rast on B♭ (or D)"). It **cannot verify the maqam label**: on 106 validation prompts a swapped
label received a strong conflict warning only 8 times; a candidate detector was 74.5% accurate and would false-alarm on 14–33% of correct
labels, so it was not deployed ([RESPONSIBLE_ML.md §C](RESPONSIBLE_ML.md)). Other difficult inputs and refusals:
[RELIABILITY_TEST_REPORT.md](RELIABILITY_TEST_REPORT.md).

## 4. Strongest scientific finding and how to verify it independently

**Claim:** on the 106 frozen validation tasks (3 seeds, 32 events, identical decoding), LSTM v1's free continuations are closer to the
human continuations than the n-gram baseline: standardized distance 0.162 vs 0.478, paired performance-bootstrap difference
**−0.316 [−0.383, −0.234]**; the stronger new pitch × interval n-gram is also further away (−0.186 [−0.253, −0.119]), although it
*predicts* held-out pitches better than LSTM v1 (1.833 vs 1.942 bits/note).

**Verify** (≈ 10 min CPU, needs the checkpoints):
```
python -m src.final_evaluation --split validation --output models/final_evaluation_v1/reviewer_rerun
```
Compare `REPORT.md` with [FINAL_EVALUATION.md §3](FINAL_EVALUATION.md): generation uses fixed per-task seeds, so distances should agree
within ±0.005 and teacher-forced bits within ±0.0005 (floating-point and thread differences only). The output records the git commit and
SHA-256 of every input; compare them with [REVIEWER_ARTIFACT_MANIFEST.json](REVIEWER_ARTIFACT_MANIFEST.json).

Faster check of the n-gram order (≈ 2 min, needs only the processed data): `python -m src.motion_study select --output /tmp/sel` →
pitch n-gram selected N = 4 at 4.6985 bits/event, interval N = 4 at 4.3758, direction N = 3 at 4.6623.

## 5. Access to private artifacts

The dataset author approved our use of the Taqāsīm dataset for this project (email, 28 October 2026), but the repository has no
explicit licence and redistribution was not discussed, so processed data and derived checkpoints are **not** on GitHub. Lawful routes:
- **Raw data:** download it yourself from the public repository (README step 1); preprocessing rebuilds `data/processed` and fails if
  the frozen split manifests differ.
- **Checkpoints:** the team shares `MAQAM_AI_models_for_Aya.zip` privately with the instructor on request; verify it with
  `python -m src.team_transfer verify --output <zip>` and `python -m src.verify_setup`.
- **Rebuild instead:** n-gram (Notebook 05, seconds), direction/interval n-grams (`python -m src.motion_study select`, 2 min),
  vibrato profile (`python -m src.pitchbend_study`), LSTM v2 (`python -m src.lstm_v2_training lstm_v2_long`, ~1 h CPU),
  LSTM v1 (Notebook 06, ~35 min CPU). v3 needs a GPU (Notebook 07). Retrained LSTMs will differ slightly from the reviewed checkpoints.

## 6. Known limitations

Outputs were reviewed and confirmed informally by Prof. Joseph Bakarji ([EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md)), but no blinded listening study or
Arabic-music specialist has rated them; 12-tone keys only (half-flats lost at transcription; tuning and vibrato are
experimental); Bayati colour fades in free generation; Rast and Bayati only; monophonic MIDI; simple synth, not an oud; data and
checkpoints are private (use approved by the author, redistribution not covered); the final test evaluation awaits team approval ([FINAL_EVALUATION.md](FINAL_EVALUATION.md)).
