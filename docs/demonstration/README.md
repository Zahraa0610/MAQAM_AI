# Application demonstration

**Video:** [MAQAM_AI_Demo.mp4](MAQAM_AI_Demo.mp4). It is 1 min 36 s long, 1088 × 576, H.264 video with AAC audio, and 9.8 MB. It plays
directly on GitHub (open the file, then **View raw** or the play button) and needs no login.

**Live studio:** <https://maqam-ai-d5qf.onrender.com/#/studio> (free hosting: the first visit after a quiet period takes about a minute
to wake up).

<img src="../figures/app/landing.png" width="640" alt="MAQAM AI landing page on the hosted site (frame from the demo video at 0:01)">

## What the video shows

The recording uses the **hosted studio** and the final configuration: **MAQAM AI — LSTM**, which is Experimental LSTM V3, checkpoint
`v3_stretch_moderate_s42`. The timestamps come from inspecting the recording frame by frame and are accurate to about ±2 s. Measured audio level: sound is present from 0:00 to 0:44 and while thread 2 plays (0:57–1:13); the other
parts are near-silent.

| Time | What happens |
|---|---|
| 0:00 | MAQAM AI landing page on the hosted site |
| 0:04 | The Composition Studio opens: upload panel, maqam choice (Rast / Bayati), empty piano roll |
| 0:06–0:15 | A short Rast melody on C (23 notes, 10.4 s) is uploaded |
| 0:16 | The prompt appears as a blue piano roll. Maqam **Rast**, tonic **C**; the studio explains why the tonic is uncertain (C and G share most notes) |
| 0:20 | Composition model **MAQAM AI — LSTM** |
| 0:24–0:34 | Settings changed: temperature **0.8**, length **16 events**, **4 threads** |
| 0:36 | **Generate continuations** ("Listening to your phrase…") |
| 0:40 | Continuations drawn in copper after the prompt; the controls for pace matching, maqam tuning and vibrato appear |
| 0:44–0:52 | **Match my melody's pace** and experimental **Maqam tuning** switched on (thread 1: 9 adjusted pitches) |
| 0:56–1:16 | **Thread 2 of 4** played with the seekable player: the playhead runs through the prompt, then the continuation |
| 1:16–1:20 | List of the four threads, each with **Listen**, **MIDI** and **WAV** |
| 1:22–1:30 | A thread is exported as **MIDI** and **WAV** (the browser's download list shows the files) |
| 1:32–1:36 | Back on the landing page |

**Not shown in the video**, but documented below and in the [Reviewer Guide](../REVIEWER_GUIDE.md):
- the hybrid n-gram baseline;
- the difficult and invalid-input cases;
- the vibrato layer.

The melody in the video is a demonstration input. For independent testing, use the two supplied examples below.

## Representative inputs for independent testing (team-authored, not from the dataset)

| File | Content | Expected tonic suggestion |
|---|---|---|
| [docs/examples/rast_example.mid](../examples/rast_example.mid) | 24-note Rast phrase on C | **C** ("profile and final note agree") |
| [docs/examples/bayati_example.mid](../examples/bayati_example.mid) | 24-note Bayati phrase ending on D | **D** (from the final note; the pitch profile disagrees, so it is marked uncertain) |

## Try it yourself (about 5 minutes)

| Step | Setting | Expected behaviour |
|---|---|---|
| 1 | Open the live studio; **Studio readiness** (bottom of the left panel) says **Generation available** | — |
| 2 | Upload `rast_example.mid` | Blue piano roll of the prompt; tonic **C** suggested |
| 3 | Maqam **Rast**, model **MAQAM AI — LSTM**, length **32 events**, **2 threads**, temperature **1.0** (default). Press **Generate continuations** | Two 32-event continuations in copper after the prompt. Measured through the API on 2 December (10 seeds × 2 threads): median 100% of notes on Rast's pitch classes (minimum 97%); no note outside ±12 semitones of the prompt; under 1 s per request |
| 4 | **Listen**: pause, scrub, or jump to the start of the continuation | Playback starts with the prompt; a marker shows where the continuation begins |
| 5 | Download **MIDI** and **WAV** | Both files download and open in other software |
| 6 | Switch the model to **N-gram — Statistical baseline** and generate again | Wider range (median 13 vs 10.5 semitones), simpler rhythm, and as low as 73% in-maqam notes in some continuations |
| 7 | Optional: **Compare 12-tone → maqam** and **Expressive vibrato** | Experimental playback layers. They change how notes are played, never which notes are generated |

The tested setting is temperature 1.0: 1.0–1.1 keeps note-to-note jumps within human variation
([temperature study](../figures/temperature_study/REPORT.md)). The video uses 0.8; a lower temperature makes note choices more predictable.

## Difficult and invalid inputs

| Case | How to try it | Expected handling |
|---|---|---|
| **Wrong maqam label** | Upload `bayati_example.mid` and choose **Rast** | The studio still generates and shows only a tonic warning ("notes point to Rast on B♭ (or D)"). It does not verify the maqam label; the musician decides ([RESPONSIBLE_ML.md §C](../RESPONSIBLE_ML.md)) |
| **Invalid file** | Upload a non-MIDI file renamed to `.mid` | Rejected before generation, with an explanation |
| **Missing model files** (local only) | Start the backend without checkpoints | Studio readiness says **Generation unavailable** and lists the missing artifacts; the API returns HTTP 503 |

All 54 expected-versus-observed cases (very long notes, pitch bends, polyphony, unknown pitches, files over 5 MB, repeated requests) are
in [RELIABILITY_TEST_REPORT.md](../RELIABILITY_TEST_REPORT.md).
