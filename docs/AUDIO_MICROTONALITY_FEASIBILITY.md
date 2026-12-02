# Audio microtonality: feasibility study

*Branch `experiment/audio-microtonality`, 2026-12-02. Experimental; not merged; nothing in production changed.*
*Results and method comparison: [AUDIO_MICROTONALITY_EXPERIMENT.md](AUDIO_MICROTONALITY_EXPERIMENT.md).*

## Verdict

**Learning microtonality from original Taqāsīm audio is not feasible right now: the audio is not available.**
The Taqāsīm repository ships MIDI only. The author's only public audio is one perception stimulus, and it is not one of
our 718 performances. Under the pre-registered gate G8 (no matched audio → no Taqāsīm cents model), **no model was trained
on Taqāsīm notes** and no labels were invented from the rule layer.

What *was* feasible, and was done:

1. **An audio-vs-MIDI check on the author's stimulus.** In its audio, written E and B sit about **45–60 ¢ low** (pYIN
   and CREPE agree), while its MIDI carries no bend on those notes ([§3](#3-the-authors-stimulus-audio-and-midi)). The
   half-flats were played but never written into the MIDI. Whether the sound came from a keyboard tuning preset or an
   acoustic instrument cannot be settled from this recording. That makes the most useful request to the author
   concrete: the **recording setup and any tuning presets**, as well as the audio.
2. **A degree-level measurement on real acoustic recordings** (Cairo Congress 1932, human-annotated tonics): Rast III
   −47.0 ¢ [−52.3, −42.3] and Bayati II −46.9 ¢ [−51.5, −27.4]. In this corpus the rule layer's offsets are as accurate
   as data-driven or context-aware alternatives
   ([experiment report](AUDIO_MICROTONALITY_EXPERIMENT.md)).

---

## 1. What was searched and what exists

| Source | What it actually contains | Rast/Bayati | Matches our MIDI? | Genuine microtones? | Licence (checked 2026-12-02) | Use |
|---|---|---|---|---|---|---|
| **Taqāsīm dataset** ([repo](https://github.com/FadiGhawanmeh/TaqasimDataset), commit `95877b9`) | `All taqasim MIDI files.zip`, `All taqasim as matlab matrices.zip`, `Saba patterns_example ngrams.zip`, a 17.7 s `illustrative audio example of iterative translation` MP3 | yes (MIDI) | — | **No.** 0 tuning messages; bends are ornaments ([MICROTONAL_SOLUTION_STUDY.md](MICROTONAL_SOLUTION_STUDY.md) §1.2) | none stated | existing dataset |
| **TaqasimMocap** ([repo](https://github.com/FadiGhawanmeh/TaqasimMocap), thesis ch. 4) | `stimuli mp3 midi and nmat.zip`: `FullStimulus.mp3` (520 s, 44.1 kHz mono), `FullStimulusMIDI.mid` (392 s, 2,855 notes), `pilotStimulus.mp3` (321 s), `ElicitAdjustedNmat.mat`; plus motion-capture matrices, questionnaires and an analysis video | maqam not labelled | **No** (§2) | **Present in the audio, absent from the MIDI** (§3) | none stated | sampler check, pipeline demonstration |
| Author's other repositories | `AMICOR` (mawwāl text corpus, used in our Notebooks 01–02), `Playground` (empty) | — | — | — | — | — |
| **Dissertation** *Ṭarab and AI* (UiO / Lorraine, defended 25 Sep 2025) | No public full text found (DUO search and web search). The UiO defence page describes the work; no WAV/video release located. | — | — | — | — | request from author |
| **EAMT 2023 paper** (the dataset's citation) | Taqāsīm: "we requested two practitioners to perform improvisations … We collected 717 improvisations" (22.09 h). Says nothing about audio, instruments or tuning. For the mawwāl corpus: "we gathered own singers, **MIDI keyboard instrumentalists** … the MIDI keyboard can emulate Arab instruments". | — | — | — | "available for use for research purposes" (AMICOR) | provenance |
| **MaqamNet** ([repo](https://github.com/Music-Intelligence-Lab/maqamnet), ISMIR 2026, commit `a6554e4`) | **Derived pitch data only, no audio.** (a) 104 commercial solo-oud taqāsīm as 5 ¢ pitch-class histograms (24 Rast, 17 Bayati), no tonic, no contours; (b) Cairo 1932 frame-level f0 with annotated tonics (22 Rast, 30 Bayati); (c) Maqam-478 Qur'anic recitation pYIN caches | yes | No | **Yes**, real acoustic performances | repository **MIT**; the audio is not distributed; we use derived data for analysis only and redistribute nothing | **(b) is the primary corpus of the experiment**; (a) failed the tonic gate |
| ORD-CC32 (Cairo 1932, Zenodo) | the source of MaqamNet (b) | yes | No | yes | not re-checked (we use only MaqamNet's derived copy) | — |
| CompMusic / Dunya, Turkish makam | Turkish makam (Arel theory), or Arab-Andalusian nawba | not Mashriqi Rast/Bayati | No | yes | CC BY-NC-SA / NC-ND | not used (different tradition, restrictive) |

**Audio rendered from our own 12-tone MIDI** was never considered as ground truth: it cannot contain information the MIDI lacks.
The only local MP3s (`Downloads/rast_lstm.mp3`, `rast_reference.mp3`, …) are project renders of exactly that kind, and were excluded.

## 2. Does the stimulus match a Taqāsīm performance?

No. Pitch-interval sequences were compared with every file in the archive. The longest shared run is 23 intervals (best
match `taqasim:0088`, Rami Bayati qanun, a training file). For comparison, *unrelated* training performances share up to 30
intervals ([RESPONSIBLE_ML.md](RESPONSIBLE_ML.md) validity audit). The stimulus is a separate 6.5-minute performance:
polyphonic (octave doublings, 111 two-note onsets), 2,182 non-zero pitch-bend messages with no declared bend range, sync
notes (MIDI 96) at 0 s and 389.5 s, and track name `1-MIDI 20`.

*Disclosure:* this exploratory scan read the note sequences of all 718 archive files, **including the 20 sealed test
performances**. It produced only overlap counts; nothing was trained, tuned or selected. None of the top-8 matches is a
test file. The formal code (`src/audio_microtonality/sources.assert_not_test`, `matched.process`) now refuses test
performances, and a unit test checks this.

## 3. The author's stimulus: audio and MIDI

Pipeline: `python -m src.audio_microtonality.matched --stimulus` (pYIN and CREPE-full; contours cached by audio SHA-256).

| Check | Result |
|---|---|
| **MIDI bends** | 42 excursions, median 0.21 s, median peak 86 ¢: ornaments. Onset bend on written E: median **0 ¢** (2% of E notes bent at all). |
| **Alignment** (chroma DTW) | Pitch-class agreement after warping **85%** (130 notes with reliable frames), vs **18%** at a random time shift. The MP3 is the audio of this MIDI. The global mapping is *not* a constant tempo ratio: a linear fit leaves a median residual of 2.6 s. An earlier three-point estimate ("audio = 1.11 × MIDI") was wrong and is withdrawn. |
| **pYIN coverage** | 71% of frames voiced, but only **5%** reach voiced probability ≥ 0.5 on this plucked, octave-doubled texture. Gate G2 fails at 0.5 (110 of 2,851 notes measured). At 0.1 (sensitivity), 404 notes are measured. |
| **Stable pitch per written pitch class** | see [§3.1](#31-two-pitch-trackers-compared) |

### 3.1 Two pitch trackers compared

CREPE-full on the whole 8.7-minute file did not finish in 3.3 CPU-hours on the laptop and was stopped (it is Step 5 of
the Colab notebook, about 1 minute on a T4). The comparison uses the 120 s excerpt densest in written E/B notes
(223–343 s, 185 E/B notes, 85 notes ≥ 0.15 s). Output: `models/audio_microtonality/pilot/stimulus_method_comparison.json`.

| Written pitch class | pYIN, conf ≥ 0.5 | pYIN, conf ≥ 0.1 | CREPE-tiny, periodicity ≥ 0.5 |
|---|---|---|---|
| C, D, F, G, A (stable degrees) | C +9.8, G −0.2 only | −0.2 … +9.8 ¢ (10 ¢ bins) | **+3.1 … +6.9 ¢** (IQR 4–18) |
| **E** | — | **−40.2 ¢** (n = 15) | **−55.0 ¢** (n = 25, IQR 12.7) |
| **B** | — | −40.2 ¢ (n = 4) | **−41.4 ¢** (n = 5, IQR 14.4) |
| Coverage of notes ≥ 0.15 s (gate G2 ≥ 60%) | 15% | 40% | 55% |
| Runtime (120 s audio, laptop CPU) | part of a 58 s full-file run | same | ≈ 1–2 min (tiny model, 4 threads) |

**Reading.**
- **Robust (both trackers):** the audio lowers written E and B by about 45–60 ¢ relative to the stable degrees. The
  MIDI writes plain E and B, with zero onset bend. Lowered E *and* B is the Rast pattern. **The half-flats are in the
  audio and absent from the MIDI.**
- **Not resolved: sampler or acoustic?** pYIN's apparent "same pitch every time" (IQR 0) was its 10 ¢ quantisation.
  CREPE shows 4–18 ¢ IQRs on *every* pitch class, stable ones included. That is mostly tracker noise on a polyphonic,
  plucked texture. Gate G1's spread test therefore cannot discriminate on this recording, and an earlier claim in this
  study (a "sampler fingerprint") is **withdrawn**.
- **Indirect evidence for keyboards/samplers:** the stimulus MIDI carries velocities, breath (CC2), modulation (CC1)
  and expression (CC11) controller data recorded alongside the audio, which is typical of a controller performance,
  not a transcription. The dataset's MIDI contains `Kontakt 5` track names. The authors state that their earlier corpus
  used "MIDI keyboard instrumentalists" emulating Arab instruments. **A hypothesis, not a finding.**
- **Author statement (email to Zahraa Jouny, 28 October 2026, recorded 2026-12-02):** the Taqāsīm dataset consists of
  improvisations "performed on different instruments (imitated on a keyboard)", microtonal notes are only implicit in the
  maqām organisation, and the MIDI files contain no microtonal pitch bends. For the **dataset**, this settles the question:
  the performances were played on keyboards emulating the instruments, so no original acoustic recordings of the 718
  performances should be expected, and any microtones in a rendering would come from the keyboard's tuning presets. The email
  does not describe the separate perception stimulus, so the stimulus finding (§3) stays as measured.
- Coverage stays below gate G2 with every tracker, so this recording could not supply reliable note-level labels even
  if it were a dataset performance.

**Consequence.** If the Taqāsīm were played through scale-tuning presets, the intended static tuning of every
performance is a small table per maqam × instrument preset. Those tables would answer our question more precisely than
any audio analysis. This is question 2 of the request in §6.

## 4. Pre-registered go/no-go criteria

Written to [configs/audio_microtonality/go_no_go_v1.json](../configs/audio_microtonality/go_no_go_v1.json) before any
half-flat position was measured. Summary:

| Gate | Criterion | Taqāsīm (matched) | Stimulus | Cairo 1932 | Oud histograms |
|---|---|---|---|---|---|
| G1 acoustic audio | per-pitch-class tuning not all at one reference; within-class spread > 3 ¢ | **no audio** | formally passes with CREPE, but the spread test is not diagnostic here (§3.1): unresolved | yes (acoustic 78 rpm) | yes (commercial) |
| G2 tracking coverage | ≥ 60% of notes ≥ 0.15 s measured / ≥ 30 s voiced | — | **fails** (pYIN 15–40%, CREPE-tiny 55%) | pass (all tracks) | n/a |
| G3 alignment | ≥ 75% and ≥ 3× chance | — | **pass** (85% vs 18%) | n/a (no MIDI) | n/a |
| G4 tonic reference | ≥ 85% within 25 ¢ of an annotation | — | — | **annotated tonics used** | **fail**: best estimator 63% |
| G5 measurement reliability | ≥ 70% of recordings give an interior peak | — | — | Rast III 78%, Bayati II 83%; **Rast VII awj 39% (fail)** | — |
| G6 sample size | ≥ 8 groups and ≥ 4 artists per maqam | — | 1 recording | Rast III 11/6, Bayati II 13/8, Rast VII 7/4 | — |
| G7 meaningful microtonality | CI excludes 0, \|median\| > 15 ¢, controls within 15 ¢ | — | — | **pass** for Rast III and Bayati II | — |
| **G8 Taqāsīm neural training** | ≥ 20 matched train/validation performances, both groups, ≥ 3 instruments | **FAIL** | — | — | — |

**Tonic estimation (G4) in detail.** A stable-degree template that never includes the half-flat being measured is
right within 25 ¢ for only 27% of the annotated Cairo recordings. The errors are almost all fourth/fifth confusions
(±500/700 ¢). Choosing among the template's candidates by the final 5% of the track raises this to 63%. A full-scale
template whose half-flat is a flat band reaches only 29–49%. Each of these is below the 85% gate, so the 41 oud
histograms (no annotations) were excluded from the primary analysis. Using the half-flat's own position to choose the
tonic was rejected as circular.

## 5. Data validity and leakage

- **Taqāsīm test set:** sealed by code. The experiment never reads test performances (apart from the disclosed overlap scan in §2).
- **Cairo 1932:** consecutive "Suite" tracks are merged into one performance group (52 tracks → 37 groups; 41 annotated
  tracks → 30 groups). Cross-validation folds hold out **whole artists** (11), so no performer is in both training and
  evaluation. All statistics (C means, D ridge weights, E network) are fitted on the training artists only. Bootstrap
  CIs resample performance groups, not notes.
- **Distribution limits (visible in every table):** 1932 recordings; Egypt 33 of 41 annotated tracks, Iraq 6, Tunisia 1,
  Algeria 1; mostly vocal with ensemble; one Turkish Mevlevi performer (Mustafa Fahreddin Dede) is labelled Bayati.
  Results describe *this* corpus, not our Jordanian Rami/Johnny performers.
- **Cross-dataset overlap:** MaqamNet's oud set and Cairo 1932 share Mohammad al-Qasabji as a name (oud set: "Taqsim bayat
  1930"). The oud set was excluded, so the question does not arise in the primary results.
- **Independence of rule B:** the DiArMaqAr median behind rule B includes the *Cairo 1929/1932b* theoretical systems (2 of
  10). B is therefore not fully independent of this corpus's era and city. B was fixed on 2026-11-24, before this study.

## 6. Request to the dataset author (ready to send)

> Dear Dr. Al-Ghawanmeh,
>
> Thank you again for recommending the Taqāsīm dataset for our EECE 490 project at AUB (citation: Al-Ghawanmeh, Jensenius
> and Smaïli, EAMT 2023). We are studying how maqam intonation could be restored in generated melodies. The MIDI files
> write half-flat degrees (e.g. Rast E, Bayati E) as ordinary 12-tone keys. In your TaqasimMocap stimulus, however,
> our pitch analysis finds the MP3's E and B notes about 45–60 cents lower than the MIDI indicates, so the half-flats
> were played but not written into the MIDI. Could you tell us:
>
> 1. *(Answered in his email of 28 Oct 2026: the dataset was performed on keyboards imitating the instruments; drop this
>    question or only ask which sample libraries were used, e.g. "Kontakt 5".)*
> 2. **If keyboards or samplers were used:** which scale-tuning presets (cents per pitch class) were active for each
>    maqam and instrument (oud, qanun, violin, nay, accordion), for the Rami and Johnny sessions? A short table would let
>    us apply exactly the intended tuning.
> 3. **Do original audio recordings (WAV/MP3) or videos exist for these performances**, with file names matching the
>    MIDI files? If so, may we use the Rast and Bayati recordings privately, for analysis only, within this course
>    project?
> 4. **Permissions:** may we (a) use the data for this non-commercial academic project, (b) share derived model checkpoints
>    privately with our instructor, and (c) publish short generated excerpts in our report? We will cite the dataset and
>    redistribute neither MIDI nor audio.
>
> With thanks, Zahraa Jouny and Aya Al Daouk

## 7. Reproduce

```powershell
python -m src.audio_microtonality.matched --stimulus      # needs librosa, soundfile>=0.12 (libsndfile>=1.1), torchcrepe
python -m src.audio_microtonality.degree_study
python -m src.audio_microtonality.neural --config configs/audio_microtonality/neural_pilot.json
python -m src.audio_microtonality.report
python -m unittest tests.test_audio_microtonality
```
External data paths and hashes: `src/audio_microtonality/sources.py` (`SOURCES`), and
`data/raw/external/maqamnet_<commit>/DOWNLOAD_MANIFEST.json` (private, git-ignored).
Colab: [notebooks/09_colab_audio_microtonality.ipynb](../notebooks/09_colab_audio_microtonality.ipynb).
