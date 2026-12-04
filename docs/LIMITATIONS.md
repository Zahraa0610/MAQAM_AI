# Current scope, limitations and future directions

*Written 2026-12-04 for the final submission. Each point gives what has been achieved, where the current scope ends, why, and a
realistic next step. Historical findings from earlier model versions are labelled as such. The supporting evidence is linked; nothing
here is new measurement.*

## 1. Dataset size and diversity

- **Achieved:** useful melodic patterns were learned from a specialised but small corpus. The corpus has 179 Rast and Bayati performances
  from the Taqāsīm MIDI dataset, split 139 / 20 / 20 by performance with no leakage. On the frozen test, LSTM v1 generated much closer to
  human continuations than the n-gram baseline (−0.260 [−0.340, −0.161]). The final model, Experimental LSTM V3, improves pitch
  prediction further on validation (1.766 vs 1.942 bits/note).
- **Boundary:** one performer group accounts for 85% of training notes. All learning curves were still improving at 100% of the data
  ([DATA_EFFICIENCY_STUDY.md](DATA_EFFICIENCY_STUDY.md)).
- **Why:** few symbolic Arabic-music corpora exist, and the dataset author recommended this one for generation
  ([EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md)).
- **Next step:** more performers and more recordings. Prof. Joseph Bakarji independently named a larger dataset as the most promising
  improvement (12 November 2026). The data-efficiency study shows that a better representation already partly compensates: the
  pitch × interval n-gram trained on 25% of the data matches the original n-gram trained on 100% (2.12 vs 2.14 pitch bits/note).

## 2. Supported maqams

- **Achieved:** two contrasting maqams, Rast and Bayati, each on any tonic (the input is transposed to the training tonic and back).
- **Boundary:** other maqams (for example Hijaz, Saba, Nahawand and Kurd) are not supported.
- **Why:** a deliberate scope decision. These two maqams have the most training data, and a narrow scope allowed a controlled, frozen
  evaluation.
- **Next step:** the pipeline (tonic-relative tokens and a maqam-conditioned model) extends to any maqam with enough performances.
  Musicians in the survey also asked for more maqams.

## 3. Maqam consistency and characteristic colour

- **Achieved:** the final model stays in the selected maqam through conditioning and learning. In the representative Rast task, a median
  of 100% of its notes fell on Rast's pitch classes (minimum 97%). Musicians rated maqam authenticity 4.92/5 (pooled samples). How this
  works, and how it differs from automatic maqam identification and hard pitch enforcement, is in [MAQAM_CONSISTENCY.md](MAQAM_CONSISTENCY.md).
- **Boundary:**
  - Long Bayati continuations use fewer of Bayati's characteristic Hijaz/Saba colour notes than musicians do (V3 6.0% vs human 15.1%,
    validation). They become plainer Bayati; they do not leave the maqam.
  - The maqam label is chosen by the user and is not verified automatically.
- **Why:** colour notes are rare in the training data, so autoregressive sampling under-produces them. Automatic maqam detection was
  tested and rejected (74.5% accuracy), because a warning that is wrong one time in five would teach users to ignore warnings.
- **Next step:** more data containing modulations, and a blinded listening study focused on Bayati colour. Four mitigations have
  already been tested and recorded as negative results.

## 4. Musical expressiveness

- **Achieved:** the representation captures pitch, note duration (16 classes), legato or detached articulation, rests, phrase boundaries
  and local tempo. Experimental V3 is a clear improvement over LSTM v1:
  - rhythm statistics are much closer to the musicians' (difference +0.558 [+0.435, +0.655] in V3's favour);
  - detached notes: V3 23%, human 26%, v1 3%;
  - it follows the pace of the user's melody (pace error 0.25 vs 0.79 for v1 on 2×-slower prompts).
- **Boundary:** dynamics, detailed ornamentation, performer-specific expression and long-range form (beyond about 64 events) are not
  modelled. The lowest musician rating was rhythmic naturalness (4.00/5), and respondents mentioned occasional sudden jumps.
- **Why:** dynamics were not part of the token representation, the source MIDI has no ornament annotations, and the data is too small
  for long-range structure.
- **Next step:** annotated ornaments and dynamics, and longer-context models trained on more data.

## 5. Microtonal representation

- **Achieved:** MAQAM AI includes two separate, optional playback layers. Both are off by default and have an A/B comparison in the studio.
  - **Maqam tuning** applies provisional half-flat offsets.
  - **Expressive vibrato** uses rates measured in the training recordings.
  - An audio study of 1932 Cairo recordings compared the rule-based tuning with a neural alternative. They tied on half-flats
    (20.4 vs 20.0 cents), so the existing rule layer was kept and nothing new was integrated.
- **Boundary:** the source MIDI stores half-flats as 12-tone keys, so the model generates 12-tone pitches and the layers re-tune them
  afterwards. Neither layer has been reviewed by an Arabic-music expert.
- **Why:** the half-flats were lost when the dataset was transcribed. The source pitch bends turned out to be vibrato and glides
  (in 23 of 159 files), not microtones ([EXPRESSIVE_PITCH_BEND_STUDY.md](EXPRESSIVE_PITCH_BEND_STUDY.md),
  [MICROTONAL_SOLUTION_STUDY.md](MICROTONAL_SOLUTION_STUDY.md), [AUDIO_MICROTONALITY_EXPERIMENT.md](AUDIO_MICROTONALITY_EXPERIMENT.md)).
- **Next step:** datasets with reliable microtonal and expressive annotations would let the model learn intonation directly; expert
  review of the provisional offsets.

## 6. Symbolic music and instrument rendering

- **Achieved:** MAQAM AI produces editable MIDI (and a WAV preview) that the musician can take into any notation or DAW software.
- **Boundary:** playback uses a simple browser synthesiser, not an oud or qanun timbre.
- **Why:** this is a design choice. The product is a symbolic co-composer for generating melodic ideas, not an audio synthesis system.
- **Next step:** optional rendering with high-quality instrument samples.

## 7. Musician evaluation

- **Achieved:** two practising musicians, an oud player and a qanun player with nine years of experience, rated three Rast and three
  Bayati listening samples. **Both found the continuations usable with minor editing (2/2).** Pooled mean ratings over 12 ratings each:
  - maqam authenticity 4.92/5;
  - melodic coherence 4.17/5;
  - continuity with the input 4.17/5;
  - rhythmic naturalness 4.00/5.
  
  The arithmetic is checked by `docs/user_evidence/verify_survey.py`
  ([MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md)).
- **Boundary:**
  - Two participants is encouraging, preliminary evidence, not a population estimate.
  - The samples are not yet mapped to models, so the ratings are not specific to V3.
  - Usefulness was self-reported, not observed in a composition task.
- **Next step:** a larger, more diverse and blinded study with model-mapped samples and an observed editing task.

## 8. Independent validation of Experimental V3

- **Achieved:** V3 was selected with decision rules fixed before the results and evaluated on 106 validation tasks with paired bootstrap
  intervals ([FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md)).
- **Boundary:** the frozen test benchmark (run once on 1 December 2026) compared LSTM v1, LSTM v2 and the two n-grams. **V3 was not part
  of it.** The test split cannot be reused for V3 without breaking its single-use protocol.
- **Next step:** a new held-out benchmark or a blinded listening comparison of V3, v1 and the hybrid n-gram. If listeners prefer v1, the
  default can be switched back with one configuration change.

## 9. Reproduction and access

- **Achieved:**
  - Every artifact has a SHA-256 entry in [REVIEWER_ARTIFACT_MANIFEST.json](REVIEWER_ARTIFACT_MANIFEST.json), and `src/verify_setup.py`
    checks it.
  - An internal rerun matched exactly.
  - The hosted studio lets anyone run the full workflow without installing anything.
- **Boundary:**
  - An independent rerun by someone outside the team has not been done yet.
  - The derived checkpoints are shared privately, because the dataset licence does not cover redistribution.
- **Next step:** an independent rerun with the access route in [REPRODUCIBILITY.md §3](REPRODUCIBILITY.md#3-data-and-checkpoints).

## 10. Human creative control

MAQAM AI proposes up to four alternatives and the musician decides what to keep, edit or discard. Musical judgement is subjective, which
is why the system offers several options rather than a single answer. It is an idea generator for sketches, not a substitute for a
musician's ear or a reference for intonation ([RESPONSIBLE_ML.md](RESPONSIBLE_ML.md)).
