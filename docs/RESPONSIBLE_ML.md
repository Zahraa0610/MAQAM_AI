# Responsible ML: three topics, checked with project evidence

*All evidence is from training/validation data and the running application; the test set was not used.*

| Topic | Who could be harmed | Strongest evidence | Status |
|---|---|---|---|
| A. Cultural representation and authenticity | Arabic-music students and composers who trust the output; the tradition itself (flattened into 12-TET) | Bayati colour fades (13.8% human → 4–6% LSTM); half-flats lost at transcription; violin-only ornament data | measured; partly mitigated (opt-in tuning, labels) |
| B. Copyright, licensing, memorization | the dataset's performers and curator; users who publish output | no explicit dataset licence; copying audit | memorization low (measured); use **approved by the dataset author** (28 Oct 2026); redistribution not covered, so data and checkpoints stay private |
| C. Human control and misleading output (**most consequential, audited**) | users who pick the wrong maqam/tonic or take a continuation as authoritative | wrong-maqam labels are almost never flagged | residual risk; mitigation tested and **rejected** |

## A. Cultural representation and musical authenticity

- **Maqam is not a fixed scale.** It includes characteristic intonation (e.g., Rast's E between E♭ and E), typical melodic paths
  (sayr), modulation and ornamentation. MAQAM AI models 12-tone keys and duration classes only; it cannot represent regional or
  personal intonation, and the half-flat degrees were already written as ordinary keys by the dataset's transcription
  ([MICROTONAL_SOLUTION_STUDY.md](MICROTONAL_SOLUTION_STUDY.md)).
- **Measured failures (validation, 32 events, 106 tasks × 3 seeds):** Bayati's Hijaz/Saba colours (pitch classes +1, +4, +6, +11) make
  up 13.8% of human continuations but 6.0% (LSTM v1), 4.4% (LSTM v2), 6.1% (pitch n-gram); v3 fades from 8.5% to 3.7% over 32 events
  ([master report §E](MAQAM_AI_MASTER_REPORT.md)). Two remedies failed under pre-registered checks (modulation oversampling; scheduled
  sampling). Rast is more predictable than Bayati for every model (e.g., LSTM v1 pitch bits/note 1.80 vs 2.04).
- **Data imbalance:** "Rami" recordings are 85% of training notes; "Johnny" performances are 0.65–0.77 bits harder for the n-gram
  (Notebook 05). Pitch-bend ornament data exist only for 20 Johnny training files, mostly violin, so the vibrato layer represents one
  group's (transcribed) practice ([EXPRESSIVE_PITCH_BEND_STUDY.md](EXPRESSIVE_PITCH_BEND_STUDY.md)).
- **Mitigations in place:** tuning and vibrato are opt-in and labelled "experimental, not reviewed by an expert"; the studio banner says
  playback is a simple 12-tone synth, not an oud; Rast and Bayati only.
- **Remaining:** two musicians (oud, qanun) rated outputs in a preliminary survey (maqam authenticity 4.92/5, n = 2;
  [MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md)), but no Arabic-music expert has reviewed the tuning offsets or ornaments.

## B. Copyright, licensing and memorization

- **Permission:** the dataset author, Dr. Fadi Al-Ghawanmeh, recommended the Taqāsīm dataset for our generation task, instead of
  AMICOR, and asked us to share our results (email to Zahraa Jouny, 28 October 2026). **Our use of the data in this project is therefore
  approved by the author.**
- **Licence:** the repository (FadiGhawanmeh/TaqasimDataset, commit 95877b9) still has **no explicit licence**, and the email does not
  address redistribution. Therefore `data/`, `models/` (derived checkpoints) and `dist/` stay git-ignored, and checkpoints are shared
  only privately with the team and the instructor. We cite the dataset in every report.
- **Memorization audit** ([src/memorization_audit.py](../src/memorization_audit.py), `models/memorization_audit_v1/`): for every
  validation continuation, the longest run of consecutive pitches that also occurs in a training performance of the same maqam, compared
  with the **human reference continuations** (what ordinary shared vocabulary looks like in this repertoire).

  | 32 events | median copied run | p95 | max | runs ≥ 16 notes | exact event-token run ≥ 16 |
  |---|---|---|---|---|---|
  | human reference | 11 | 17 | 20 | 9.4% | 0% |
  | LSTM v1 | 10 | 13 | 17 | 1.6% | 0% |
  | LSTM v2 | 10 | 14 | 19 | 3.1% | 0% |
  | pitch n-gram | 10 | 14 | 19 | 1.6% | 0% |
  | pitch × interval | 10 | 13 | 18 | 1.6% | 0% |

  Models copy **less** than the musicians' own continuations share with training performances. One of 4,770 generations (an
  exploratory three-expert n-gram, 64 events) contains a 22-note run, longer than any human reference (20). At 64 events LSTM v2 has
  7.9% runs ≥ 16 notes and one exact 16-event token run: longer outputs copy more, so longer continuations deserve more caution.
- **Data leakage audit** ([src/validity_audit.py](../src/validity_audit.py)): no duplicate files, no leakage group spans splits; held-out
  performances share no longer passages with training (max 28 intervals) than unrelated training performances share with each other (30).

**Optional follow-up (only if we want to publish checkpoints or audio; use is already approved).** Original request template:
> Dear Dr. Al-Ghawanmeh, we are students in EECE 490 (Introduction to Machine Learning) at the American University of Beirut. We use the
> Taqāsīm MIDI dataset (commit 95877b9, cited as Al-Ghawanmeh, Jensenius and Smaïli, EAMT 2023) to train small melody-continuation
> models for a course project. The repository has no explicit licence. May we (1) use the data for this non-commercial academic project,
> (2) share derived model checkpoints privately with our instructor for grading, and (3) publish short generated excerpts in our report?
> We will cite the dataset and will not redistribute the MIDI files. Thank you.

## C. Human control, misleading outputs and deployment risks (most consequential risk)

**Why most consequential:** the studio returns continuations labelled with the maqam the *user* chose. If the label or tonic is wrong,
or the continuation drifts, a learner can take a non-maqam melody as an example of the maqam, and nothing in the audio tells them.

**Audit** ([src/maqam_check_audit.py](../src/maqam_check_audit.py), 106 validation prompts, each declared with its correct and its swapped maqam):

| Check | Correct label | Swapped label (Rast ↔ Bayati) |
|---|---|---|
| Existing tonic check leaves the declared tonic unconfirmed (uncertain or conflict) | 85.8% | 94.3% |
| … of which "conflict" (strong warning) | – | 8 of 106 |

The tonic check is a tonic hint, not a maqam detector: on 32-event prompts it is "uncertain" for most melodies whichever maqam is
declared, so a **wrong maqam is practically never flagged** (Rast on C and Bayati on D share almost every 12-tone key).

**Mitigation tested and rejected:** choose the (maqam, tonic) whose pitch n-gram explains the prompt best. Accuracy 74.5%; as a warning
it would also fire on 14–33% of correctly labelled prompts (thresholds 0.2–0 nats/event). A warning wrong one time in five would teach
users to ignore warnings, so it was not deployed.

**Other risks checked end to end** ([RELIABILITY_TEST_REPORT.md](RELIABILITY_TEST_REPORT.md), 54/54 cases as expected): invalid MIDI,
empty files, > 5 MB, polyphony (> 30% removed), too few notes, mostly out-of-range pitches, unsupported maqam and invalid settings are
refused with clear codes; lossy steps (pitch bends ignored, transposition, duration classes, 12-tone keys) are listed under "What changed";
wrong tonic gets a conflict warning with a one-click fix; repeated requests are deterministic per seed; missing checkpoints disable
generation with a status message (503), never a silent failure. Long-continuation drift and loops are measured
([TEMPERATURE study](figures/temperature_study/REPORT.md); master report §E).

**Residual risks and guidance for users**
- The maqam label is the user's responsibility; the system cannot verify it. **Reject or edit** a continuation that leaves the maqam's
  notes, loses the characteristic colour (especially Bayati), loops, or drifts in register after ~32 events.
- Tuning and vibrato are experimental illustrations, not authoritative intonation.
- Use the output as a suggestion to listen to and edit, never as a reference recording of the maqam.

## D. Privacy, performer representation and intended use

- **Privacy of users:** the backend reads an uploaded MIDI file in memory to produce continuations. The application code does not write
  uploads to disk or keep them after the response (`app/backend/service.py`, `src/inference.py`). The hosting platform's own request
  logs are outside the application's control.
- **Privacy of participants:** the musician survey is reported only as aggregate counts and anonymised quotations. One respondent
  allowed attribution and the other asked for anonymity, so all feedback is anonymous. Raw form responses are not in the repository
  ([user_evidence/MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md)).
- **Performer representation:** the dataset's two performer groups are credited through the dataset citation. Their unequal share of
  the training data (85% / 15% of notes) is reported above, because the model mostly reflects one group's transcribed practice.
- **Attribution:** the Taqāsīm MIDI dataset (Al-Ghawanmeh, Jensenius and Smaïli, EAMT 2023) is cited in the README and in the
  application's research notes. Its use was recommended and approved by the dataset author (email of 28 October 2026). The MIDI files
  and derived checkpoints are not redistributed.
- **Intended use:** an idea generator for musicians and students sketching in Rast or Bayati, who listen to, edit and choose among
  several suggestions. It is not intended as a teaching reference for intonation, a maqam classifier, or a source of finished
  recordings. Maqam consistency is explained in [MAQAM_CONSISTENCY.md](MAQAM_CONSISTENCY.md); scope and next steps are in
  [LIMITATIONS.md](LIMITATIONS.md).
