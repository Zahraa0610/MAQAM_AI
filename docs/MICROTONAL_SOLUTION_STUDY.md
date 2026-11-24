# Microtonal maqam tuning: solution study and prototype

*MAQAM AI · 2026-11-24 · status: investigation and prototype. **Update:** Option A is now integrated
into the studio as an opt-in experimental setting, with 12-TET kept as the default. See
[MICROTONAL_INTEGRATION_REPORT.md](MICROTONAL_INTEGRATION_REPORT.md).*

## Summary

- **The microtones were lost before our pipeline started.** The Taqāsīm MIDI files write every
  half-flat degree as an ordinary 12-tone key. None of the 718 files contains a tuning message.
  Pitch bends appear in only 26 of the Rast/Bayati files, and they are short ornamental glides,
  not a quarter-tone code. Our preprocessing, the LSTMs and the website do not lose any extra
  intonation information.
- **The intended tuning can largely be recovered from maqam, tonic and the written key.** The
  transcribers already chose keys by melodic direction. For example, Rast's B half-flat (*awj*,
  used going up) is written as B, and the descending B♭ (*ʿajam*) is written as B♭. A
  pitch-class rule plus a small context guard therefore retunes the right notes in the large
  majority of cases.
- **Recommendation: Option A.** Keep the trained LSTMs. Add a context-aware tuning layer at
  playback and export time. Browser playback needs one Web Audio `detune` value per note. MIDI
  export uses pitch bends. This needs no retraining and is verified end to end in the prototype.
- **Option B** (a learned tuning predictor) has no trustworthy labelled data. **Option C** (a
  `pitch + cents` representation) would only move the same approximation into new tokens and
  would force retraining. Neither should be attempted before 30 November.
- **Oud.** I found no oud sample library that is verifiably licensed for reuse. The prototype
  demonstrates tuning with the project's existing CC0 guitar and with a clearly labelled
  synthetic plucked-string ("oud-like") model. Both respond exactly to cents offsets.
- **The offsets are provisional:** Rast III −46 ¢, Rast VII (ascending) −50 ¢, Bayati II −50 ¢.
  They are the median of 20th-century theoretical tuning systems in DiArMaqAr. They are not
  measurements of our performers and not expert-reviewed.

---

## 1. Repository audit

### 1.1 Where pitch information is lost or approximated

| Stage | Evidence | What happens to pitch |
|---|---|---|
| **Original transcription** (before us) | Dataset audit below; [src/tuning.py](../src/tuning.py) docstring | Half-flat degrees were already written as 12-TET keys: Rast E (+4) is 14.3% of training notes and E♭ (+3) only 1.3%; Bayati E (+2) is 12.6% and E♭ (+1) only 1.7%. **This is the main loss, and we cannot undo it from the files.** |
| MIDI parsing | [src/taqasim.py:114-141](../src/taqasim.py#L114-L141) `extract_notes` | Records `onset_bend` for each note. Nothing else is lost. |
| Preprocessing / tokenization (v1) | [src/taqasim_preprocessing.py:189](../src/taqasim_preprocessing.py#L189), [:252-257](../src/taqasim_preprocessing.py#L252-L257) | Events keep only `pitch_offset` (an integer key relative to tonic C4 or D4), so `onset_bend` is dropped. Given 1.2 below, this discards no useful tuning. |
| v3 representation | [src/v3/representation.py](../src/v3/representation.py) `P:<offset>` tokens; [src/v3/serve.py](../src/v3/serve.py) | Same integer offsets as v1. v2 uses the v1 vocabulary. |
| Upload inference | [src/inference.py:179-180](../src/inference.py#L179-L180) | Pitch bends in uploads are ignored, with a warning. |
| Tuning layer | [src/tuning.py](../src/tuning.py), [src/inference.py:283](../src/inference.py#L283), [:331](../src/inference.py#L331) | Only the `EQUAL_TEMPERAMENT` profile is used. Unreviewed profiles are refused unless explicitly allowed. `bend_value()` exists but is never called. |
| MIDI export | [src/inference.py:66-89](../src/inference.py#L66-L89) `_timeline_to_midi` | One channel, GM program 24 (nylon guitar), note on/off only. No pitch bend or RPN messages. |
| Browser playback / WAV | [app/frontend/src/audio.ts:9](../app/frontend/src/audio.ts#L9), [:26](../app/frontend/src/audio.ts#L26) | `frequency(pitch)` is pure 12-TET. `oscillator.detune` is never set. |
| Upload preview | [app/frontend/src/midi.ts](../app/frontend/src/midi.ts) | Keeps only `note.midi`. Pitch bends are not read. |
| Piano roll | [app/frontend/src/components.tsx:98-125](../app/frontend/src/components.tsx#L98-L125) | Integer rows only (`rows = high - low + 1`). |
| Status text | [app/backend/service.py:19-20](../app/backend/service.py#L19-L20) | Already says honestly: "Playback uses 12-tone MIDI keys; half-flat maqam degrees are not tuned." |

### 1.2 Microtonal information in the original MIDI files

I re-audited every file in the pinned archive: `data/raw/taqasim/taqasim_midi.zip`, SHA-256
`1fbe826a…989c6`, matching [src/taqasim.py](../src/taqasim.py). I read the archive in place
and extracted nothing. Script: [src/microtonal/dataset_audit.py](../src/microtonal/dataset_audit.py).
Output: `models/microtonal_prototype/dataset_audit.json`.

| Check | Result |
|---|---|
| Files parsed | 718 |
| MIDI Tuning Standard SysEx (`F0 7E/7F … 08 …`) | **0 messages; no SysEx at all** |
| Files that set RPN 0 (pitch-bend range) | 381. Wherever it is set, the value is **±12 semitones** (CC6 = 12) |
| Files with any non-zero pitch bend | 74 of 718 (all 8 maqams; violin 37, oud 15, qanun 15, nay 7) |
| Rast + Bayati files with non-zero bends | **26** (15 Rast, 11 Bayati). All are Johnny-group files, and all set the range to ±12 |
| Shape of the bends | Runs of about 8–30 messages that rise and return to 0 within about 0.1–0.3 s. Example: Rast oud "46.mid" at 20.25 s rises to 621 (+91 ¢) and is back at 0 by 20.40 s. These are scoops, vibrato and slides. |
| Bend extent | Clipped at exactly ±1365 = 8192/6, which is **±200 ¢ at ±12 semitones**. The earlier "1–12 ¢" estimate in [maqam_tuning_and_representation.md](archive/maqam_tuning_and_representation.md) assumed ±2 semitones; with the real ±12 range the bends are ±6–200 ¢. |
| Share of notes bent at all (Rast / Bayati) | Rast E (+4): 24 of 7,831 (0.3%). Rast F (+5): 58 of 8,377. Bayati E (+2): 9 of 6,767. **Bends are spread over every degree, not concentrated on the half-flats.** |
| Direction on the half-flat degrees | Rast E bends go **up** (median +128 ¢), the opposite of a half-flat correction. |
| Text / marker meta | Track names only ("Kontakt 5", "accordion", drum names). No tuning labels. |

**Conclusion.** The files hold no consistent microtonal encoding. The bends are expressive
ornaments on a small minority of notes. Preprocessing discards nothing that could label
intended tuning.

### 1.3 Can intended tuning be recovered from maqam, tonic and context?

Mostly yes. I measured melodic direction around each ambiguous key in the frozen **training**
split only (139 performances).

| Maqam | Key | Count | Next note higher | Next note lower | Interpretation |
|---|---|---:|---:|---:|---|
| Rast | +11 (B) | 2,885 | **66%** | 29% | B half-flat, *awj*, used ascending |
| Rast | +10 (B♭) | 2,379 | 29% | **61%** | *ʿajam*, used descending: a genuine B♭ |
| Rast | +3 (E♭) | 587 | 40% | 52% | Within 8 notes of B♭/F♯/A♭ 14–27% of the time: a modulation colour (Nahawand/Hijaz). Keep as E♭. |
| Rast | +4 (E) | 6,444 | 48% | 46% | Within 8 notes of a foreign accidental only ≤ 2% of the time: *segāh* |
| Bayati | +2 (E) | 5,248 | 50% | 42% | *segāh* |
| Bayati | +1 (E♭) | 691 | 27% | 59% | Kurdī colour; keep |
| Bayati | +9 (B) | 2,080 | 52% | 40% | **Ambiguous.** Canonical Bayati uses B♭. This may be B half-flat (Rast on G) or a true B. Left at 12-TET; expert question. |

DiArMaqAr's own Rast entry describes exactly this asymmetric descent: *awj* when ascending,
replaced by *ʿajam* when descending (citing al-Shawwā 1946, al-Ṣabbāgh 1950 and al-Ḥilū 1961).
So the transcribers' key choice already carries the direction information. A rule only has to
lower +4 and +11 (Rast) and +2 (Bayati) and leave everything else alone.

**What cannot be recovered:** a modulation that uses no foreign key. For example, Rast moving
to ʿAjam on C (where E and B really are natural) is written with exactly the same keys. A
guard can catch modulations that introduce a foreign accidental (F♯, E♭, A♭, C♯) and nothing
more.

### 1.4 Microtonal playback without retraining?

**Yes.** Tuning is a per-note cents value added after generation. Nothing in the model, its
vocabulary or its checkpoints changes. Verified in the prototype (section 6).

### 1.5 Can the existing backend and frontend support microtonal export?

**Yes, with small changes.**

- **Backend:** `mido` writes pitch-bend and RPN messages. [src/tuning.py](../src/tuning.py)
  already has `bend_value()`. The prototype's `write_microtonal_midi` is a drop-in replacement
  for `_timeline_to_midi`.
- **Frontend:** Web Audio `OscillatorNode.detune` and `AudioBufferSourceNode.detune` take cents
  (present in `lib.dom.d.ts`). The installed `@tonejs/midi` reads `track.pitchBends` (checked
  in `node_modules/@tonejs/midi/dist/Track.d.ts`). `OfflineAudioContext` WAV export inherits
  `detune` automatically.

---

## 2. External sources (verified 2026-11-24)

| Source | What it actually provides | Rast & Bayati? | Numerical tuning? | Context / modulation? | Reuse and licence | Verdict |
|---|---|---|---|---|---|---|
| **DiArMaqAr** (diarmaqar.net; [GitHub](https://github.com/Music-Intelligence-Lab/DiArMaqAr)) | Public JSON REST API, no key, "no rate limits". 29 tuning systems (al-Kindī 874 to Allami 2025), 145 maqāmāt, ajnās, modulation lists | **Yes**: `maqam_rast` (23 systems), `maqam_bayyat` (25 systems) | **Yes**: cents for each degree, ascending and descending, `pitchClassDataType=cents` | Theoretical: lists the ascending and descending forms and possible modulations (*intiqāl*). It does **not** label notes in a performance. | **No LICENSE file** in the repository and no licence on the docs pages (checked). Treat the data as all rights reserved. The cents values from historical treatises are cited as facts, and the JSON is not redistributed. | Best source for documented provisional offsets. Not a predictor. |
| **Tanghīm** ([GitHub](https://github.com/Music-Intelligence-Lab/tanghim)) | VST3/CLAP (and AU on macOS) DAW plugin. Takes tuning tables from DiArMaqAr and sends them via MTS-ESP, MPE or mono 14-bit pitch bend. Sliders of ±150 ¢ per pitch class. | Yes, through DiArMaqAr | Yes (tables) | No. The user picks the maqam; tuning is a fixed table per pitch class. | **No licence stated.** Desktop only, no browser version. Its MIDI export is "all scale degrees played simultaneously as a chord", not bent melodies. | Confirms that pitch-class tables plus pitch bend or MPE is standard practice. No tuning model. Not reusable in our web app. |
| **MaqamNet** ([GitHub](https://github.com/Music-Intelligence-Lab/maqamnet), ISMIR 2026) | Code (**MIT**) plus derived pitch data: pitch histograms for 104 oud taqāsīm, Cairo 1932 pitch tracks (56 with tonic annotations), Maqam-478 pYIN caches | "7 shared families"; Rast and Bayati are not confirmed by name | Raw histograms and pitch tracks; **no per-note cents table** | Maqam identification only | Code MIT; licence of the derived data not stated | Could later *measure* real segāh intonation (see Option B). Not usable before 30 November. |
| **ORD-CC32** ([arXiv 2506.14503](https://www.arxiv.org/abs/2506.14503)) | Cairo Congress 1932 recordings with maqām tags, manually labelled tonics and pitch features | Likely includes Rast/Bayati (not verified per recording) | Pitch tracks plus tonic, not note labels | No | Zenodo; licence not checked | Best candidate for an empirical study of intonation after the deadline |
| **CompMusic tomato / MORTY** ([UPF](https://repositori.upf.edu/items/45f80fc4-489b-4611-a854-b9da87ac56a7)) | Turkish makam audio analysis: tonic identification, makam recognition, pitch distributions | Turkish makam theory (Arel), not Arabic Rast/Bayati | Yes, for Turkish makam | No | Code **AGPL-3.0**. Data **CC BY-NC-SA 4.0** (non-commercial). Some steps need MATLAB Runtime. | Wrong tradition and a restrictive licence. Do not integrate. |
| **Arabic performance audio with annotated intonation** | None found with per-note intonation labels. Al-Derbi & Al Matani (Rast Musicology J., 2026) measure intervals in cents with Praat, but I did not find Rast/Bayati values. | n/a | n/a | n/a | n/a | No dataset of labelled ground truth exists for us |
| **Microtonal MIDI mechanisms** | (a) Pitch bend after RPN 0. (b) MPE (one channel per note). (c) MTS SysEx (real-time or bulk). (d) MTS-ESP (plugin IPC, not a file format). | — | — | — | Open standards | **(a) with channel rotation**: works in every GM player and DAW and survives `@tonejs/midi`. MTS SysEx is poorly supported in browser and GM players. |
| **Browser engines** | Web Audio `detune` (cents) on oscillators and buffer sources is standard. Tone.js and smplr wrap the same parameter. | — | — | — | — | Native Web Audio is enough. No new dependency. |
| **Oud samples** | Searches of FreePats, SFZ Instruments, VSCO 2 CE, VCSL and general CC catalogues found **no oud multisample** with a clear reuse licence. GM has no oud program. Freesound may hold individual CC0 oud notes, but these would need curating per file. | — | — | — | — | No drop-in legal oud. See section 4. |

**Could not verify:** whether Freesound has a complete CC0 oud note set; the per-recording
maqām list in ORD-CC32 and MaqamNet; DiArMaqAr's intended licence. Verification steps: search
Freesound for "oud" with the CC0 filter and check pitch coverage of about D2–G4; read the
ORD-CC32 Zenodo metadata; email the Music Intelligence Lab about licensing.

### 2.1 DiArMaqAr numbers used for the provisional profile

Deviation from the key the Taqāsīm files actually write, in cents. 20th-century systems:
Meshshāqa 1899, Ronzevalle 1904, al-Khulaʿī & Rāgheb 1904, al-Dīk 1926a, Cairo 1929,
Cairo 1932b, Mukhtār & Musharrafa 1944, al-Ṣabbāgh 1954, 24-EDO and Allami 2025.

| Degree | Written key | Median, 20th-c. systems | Range, 20th-c. systems | All systems (23–25) |
|---|---|---:|---:|---:|
| Rast III (segāh) | E (+4) | **−46.2** | −50.1 … −26.6 | −45.5 (−67 … −14) |
| Rast VII ↑ (awj) | B (+11) | **−49.6** | −52.8 … −29.0 | −48.0 |
| Rast VII ↓ (ʿajam) | B♭ (+10) | −0.1 | −5.4 … +19.6 | −3.9 |
| Bayati II (segāh) | E (+2) | **−49.5** | −50.9 … −32.3 | −49.4 |
| All other Rast/Bayati degrees | — | within ±3 | about ±20 | — |

The spread of about 20 ¢ between theorists is itself a reason to keep the values adjustable.

---

## 3. Architecture comparison

### Option A: keep the LSTMs, add a tuning layer (recommended)

The LSTM generates keys as it does today. A post-processor
([src/microtonal/maqam_tuning.py](../src/microtonal/maqam_tuning.py)) adds `cents` to each note:

1. Candidate degrees are Rast +4 (E) and +11 (B), and Bayati +2 (E), in any octave and
   relative to the chosen tonic.
2. Every other key, including B♭, E♭, F♯ and Bayati B, stays at 12-TET.
3. **Guard:** if a foreign accidental occurs within ±4 notes *in the same phrase*, the candidate
   is left at 12-TET and marked low confidence. The foreign sets are Rast {D♭, E♭, F♯, A♭}
   and Bayati {E♭, F♯, G♯, C♯}. A phrase break is a silence longer than 1 s, as in v1/v3.
4. Each note carries `degree`, `reason` and `confidence`, so every decision can be audited.

**How much context is needed?** On the frozen validation split, the guard fires on **3.5%**
of Rast candidates (36 of 1,018) and **7.2%** of Bayati candidates (54 of 751). Retuned notes
are 21.7% of Rast notes and 10.3% of Bayati notes. A ±4-note window inside a phrase is enough
to catch accidental-marked modulations. Wider windows mostly suppress correct retunings.

**Failure modes:** a modulation without a foreign key (Rast → ʿAjam on C) is retuned wrongly.
A chromatic passing E next to an F♯ is wrongly kept at 12-TET. A user-chosen tonic that is
wrong shifts every degree. All three are visible in the per-note explanation.

### Option B: context-sensitive tuning predictor

| Requirement | Do we have it? |
|---|---|
| Labelled intended cents per note | **No.** No MTS, no consistent bends, and the 0.3% of bent notes are ornaments. |
| Audio aligned to our MIDI | **No.** The Taqāsīm dataset ships MIDI only. |
| External labelled datasets | **No.** Found pitch tracks and histograms (MaqamNet, ORD-CC32) without per-note labels. |

A supervised model would have to learn from rule-generated labels, which only reproduces
Option A at higher cost and with false authority. **Do not train one.**

Honest alternatives that do not invent ground truth:

- **Rule-based (Option A) plus confidence.** Implemented.
- **Probabilistic jins tracking.** An HMM whose hidden states are ajnās (Rast on C, Nahawand on
  C, Ajam on C, Hijaz on D, …), with emission probabilities taken from DiArMaqAr pitch-class
  sets. The state posterior gives each candidate a probability of being a half-flat. This is
  explainable and needs no labels, but it is about 2–3 days of work plus evaluation, and it
  still cannot separate Rast from ʿAjam on C without other cues. **After the deadline.**
- **Empirical calibration of the offsets themselves** (not of per-note decisions). Measure the
  segāh position in Rast/Bayati recordings from ORD-CC32 or MaqamNet pitch tracks. This would
  replace the theoretical −46/−50 with measured performance values. A worthwhile follow-up.

If an uploaded MIDI already contains a stable onset bend near a half-flat (for example from
Tanghīm's mono pitch-bend mode or a quarter-tone keyboard), that observed value can override
the rule for that note. The prototype does not do this yet; it is a small, optional extension.

### Option C: change the internal representation (`pitch + cents` or degrees)

| Question | Answer |
|---|---|
| Compatible with trained v1/v2/v3? | No. The vocabularies (374 tokens for v1, frozen for v3) and their embeddings would change. |
| Requires retraining? | Yes, every model plus the n-gram baselines and evaluations. |
| Enough information in the files? | **No.** Training cents would be 0 everywhere except about 0.3% ornamental bends. Any useful cents would have to come from the Option A rule. |
| Genuine improvement or the same approximation moved? | The same approximation moved. The `cents` token would be a deterministic function of key, maqam and context, which adds sequence length and nothing the model can learn. A **scale-degree** representation (degree ± accidental) is more interesting for transposition and modulation modelling, but it needs the same jins inference to assign degrees. |
| MIDI import/export compatibility | Possible: export through pitch bends; import by rounding to keys plus cents. |

**Decision: do not adopt Option C before 30 November.** It would cost retraining and
re-evaluation time with no new information to learn from, and it would risk the frozen
experimental record (splits, test set, checkpoints). Revisit only if a corpus with real
intonation becomes available, for example audio transcribed with continuous f0.

### Comparison

| Criterion | A: tuning layer | B: learned predictor | C: new representation |
|---|---|---|---|
| Impact on what the user hears | **High.** 13–28% of Rast and 0–10% of Bayati continuation notes change (measured on round-2 outputs). | Same as A at best | Same as A at best |
| Musical correctness | Good for the main degrees; misses foreign-key-free modulations | Not demonstrable without labels | Same as A |
| Data and scientific validity | Documented, cited, adjustable. Offsets are theory, not measurement. | No ground truth: invalid as supervised learning | No intonation in the data |
| Engineering complexity | Low: about 150 lines (Python) and about 30 lines (TypeScript) | High | Very high |
| Compatible with v1/v2/v3 | **Yes, all of them unchanged** | Yes | No |
| Retraining | None | Model training (on invented labels) | All models |
| Browser and MIDI export | Verified: `detune` and pitch-bend MIDI | Same as A | Same as A |
| Oud feasibility | Independent of the option | Same | Same |
| Time to production | **About 2 days** | 1–2 weeks and not defensible | 1–2 weeks plus re-evaluation |
| Main risk | Wrong offsets or missed modulations, mitigated by a toggle, sliders and explanations | Pseudo-science | Deadline and frozen-record risk |

---

## 4. Oud playback

**An oud sound alone does not solve tuning**, and conversely tuning works with any instrument
that accepts fractional pitch. Both renderers were tested for real pitch response by measuring
f0 in the audio.

| Option | Responds to cents? (measured) | Legal status | Integration | Verdict |
|---|---|---|---|---|
| **Existing browser synth + `detune`** (production `audio.ts` voice) | **Yes**: requested −46/−50/0/−25 ¢ → measured −45.8/−50.2/0.0/−25.1 ¢ (headless Edge, `OfflineAudioContext`) | Our own code | One line (`oscillator.detune.value = cents`) | **Ship first** |
| **CC0 FreePats nylon guitar** (already in the repo; Python sampler) | **Yes**: maximum error 0.2 ¢ over 42 notes, once the sample is chosen by written key. Choosing by fractional pitch switched recordings and caused up to 17.7 ¢ error, a bug found and fixed. | CC0 | Python offline now. Browser: load the WAV regions plus `AudioBufferSourceNode.detune` (about 1 day). | Good for listening packages |
| **Synthetic "oud-like" plucked double course** (Karplus–Strong, 2 strings ±1.5 ¢, body resonances) | **Yes**: maximum error 3.6 ¢; most notes under 1 ¢ | Our own code; no samples | Python offline now. A browser port needs an AudioWorklet or precomputed buffers (about 1–2 days). | **Must not be called an oud.** Closer to a plucked fretless timbre than the guitar; label it "oud-like synth". |
| **Real oud samples** | Would respond via `detune` or resampling | **No verifiably licensed source found** | Would need curation from Freesound CC0 files (pitch-map, trim, loudness-match) | Stretch only, after a licence check |
| **External MIDI playback** (DAW/GM synth with an oud patch) | Yes, through our pitch-bend MIDI with RPN 0 = ±2 | The user's own synth | Nothing to build: the exported MIDI already works | Document it for power users |

---

## 5. Prototype: what was built

All new files. No existing source file, checkpoint, split, test data or production default
was modified.

| Path | Purpose |
|---|---|
| [src/microtonal/maqam_tuning.py](../src/microtonal/maqam_tuning.py) | Context-aware tuning layer: profiles (provisional DiArMaqAr, 24-EDO, no-guard), `annotate()` and `summary()` |
| [src/microtonal/render.py](../src/microtonal/render.py) | Pitch-bend MIDI writer and an independent verifier. Guitar and oud-like renderers. f0 measurement. |
| [src/microtonal/build_examples.py](../src/microtonal/build_examples.py) | Builds every example, verification report and the browser data |
| [src/microtonal/dataset_audit.py](../src/microtonal/dataset_audit.py) | Read-only audit of the original archive |
| [tests/test_microtonal.py](../tests/test_microtonal.py) | 13 tests: rules, guard, octaves, tonic, pitch-bend round trip, RPN, audible shift |
| [prototypes/microtonal/index.html](../prototypes/microtonal/index.html) | Standalone browser A/B page: sliders, guard toggle, piano roll at tuned height, per-note table, MIDI and WAV export |
| `models/microtonal_prototype/` | Generated examples, `verification_summary.json`, `dataset_audit.json` |

### 5.1 Examples

| Example | Source | Notes | Retuned | of them in the continuation | Kept by guard |
|---|---|---:|---:|---:|---:|
| `generated_rast_task03` | v3_stretch_moderate_s42, round-2 task 3 (validation) | 63 | 16 | 7 | 1 (B next to F♯) |
| `generated_bayati_task02_lstm_v1` | **LSTM v1 (production default)**, round-2 task 2 | 64 | 8 | 8 | 0 |
| `generated_bayati_fresh_v3` | Fresh **inference only** with v3_stretch_moderate_s42 on validation task `taqasim:0073:cut00270`. Fixed rule: the Bayati prompt with the most E. | 91 | 15 | **0** (the model jumped up an octave and played no E) | 4 (E next to F♯) |
| `generated_bayati_task01` | v3_stretch_moderate_s42, round-2 task 1 | 64 | **0** (upper register, no E): the correct "nothing changes" case | 0 | 0 |
| `context_demo_rast` | Handcrafted (labelled as such) | 32 | 3 | — | 2 |
| `context_demo_bayati` | Handcrafted | 29 | 2 | — | 2 |

The context demos are built to show when tuning **stays unchanged**:

- **Rast, ascending:** E −46, B −50.
- **Rast, descending:** B♭ unchanged, E −46.
- **Rast, phrase with F♯:** E kept at 12-TET.
- **Rast, Nahawand-coloured phrase:** E♭ unchanged.
- **Bayati, both directions:** E −50, B♭ unchanged.
- **Bayati, Hijaz on D:** E♭ and F♯ unchanged.
- **Bayati, E next to F♯:** kept at 12-TET.

How often continuations actually contain retunable notes (all 40 round-2 stimuli, continuation
part only):

| | human ref. | LSTM v1 | v3_main | v3_modulation | v3_stretch |
|---|---:|---:|---:|---:|---:|
| Rast | 13.0% | 27.8% | 19.5% | 21.5% | 15.3% |
| Bayati | 0.0% | 10.5% | 5.6% | 1.6% | 2.4% |

The four round-2 Bayati excerpts sit high in the register. Even the human continuations play no
E there, so Bayati changes will be heard less often than Rast changes.

### 5.2 Verification results

Every row passed. Source: `models/microtonal_prototype/verification_summary.json`.

| Example | MIDI: keys identical, max cents error | Guitar: measured − expected (max) | Oud-like: measured − expected (max) | Loudness 12-TET / maqam (active RMS) |
|---|---|---:|---:|---|
| generated_rast_task03 | ✓, 0.004 ¢ | 0.2 ¢ | 3.1 ¢ | −20.00 / −20.00 dBFS |
| generated_bayati_task02_lstm_v1 | ✓, 0.000 ¢ | 0.1 ¢ | 3.6 ¢ | −20.00 / −20.02 |
| generated_bayati_fresh_v3 | ✓, 0.000 ¢ | 0.0 ¢ | 0.04 ¢ | −20.00 / −20.00 |
| generated_bayati_task01 | ✓, 0 bends (correct) | 0.0 ¢ | 0.0 ¢ | −20.00 / −20.00 |
| context_demo_rast | ✓, 0.004 ¢ | 0.16 ¢ | 1.1 ¢ | −20.00 / −20.00 |
| context_demo_bayati | ✓, 0.000 ¢ | 0.05 ¢ | 0.04 ¢ | −20.00 / −20.00 |

Further checks:

- **Independent MIDI readers agree.** `mido` (with RPN-aware decoding) and the website's own
  `@tonejs/midi` decode the same cents for every file (`[-50, -46, 0]` for Rast and `[-50, 0]`
  for Bayati).
- **Browser-built MIDI** (JavaScript `buildMidi` in the prototype page) passes the same Python
  verifier: 63 and 64 notes, maximum error 0.004 ¢.
- **Browser audio.** Web Audio `detune` on the production voice measures within 0.2 ¢ of the
  request. The page loads with no console errors in headless Edge, and the guard toggle changes
  the count from 16 to 17 retuned notes, as expected.
- **Same-recording check.** In the guitar test, the unchanged note is sample-identical between
  the two renders; only the retuned note differs.
- **Test suites.** `pytest tests/test_microtonal.py`: 13 passed. The full suite: 197 passed,
  1 skipped.

### 5.3 MIDI format exported

Format 1, one track, 480 ticks per beat, 120 bpm (same timing as production). Each of channels
0–3 gets program 24, then RPN 0 = 2 semitones and 0 cents (CC101 0, CC100 0, CC6 2, CC38 0,
then RPN null), then bend 0. Notes rotate across channels, and every `note_on` is preceded, on
the same tick, by a pitch bend on its own channel. The resolution is 0.024 ¢.

Players that ignore pitch bend play the written keys, so the file degrades to the current
12-TET output. The `continuation` marker is preserved.

---

## 6. Recommendation and plan before 30 November

**Adopt Option A as an opt-in "Maqam tuning (provisional)" switch, with 12-TET kept as the
default** as instructed. Promote it to the default only after listeners with Arabic-music
training approve it (step 3).

| Day | Work | Files | Done when |
|---|---|---|---|
| **Tue 25** | Backend: move `annotate()` and `write_microtonal_midi()` into production behind a request field `tuning: '12tet' \| 'maqam_provisional'` (default `12tet`). Return `cents`, `reason` and `confidence` for each note, for both prompt and continuation. Add pitch-bend MIDI for both downloads. Keep `src/tuning.py`'s "unreviewed" warning and pass it through. | `src/inference.py`, `app/backend/schemas.py`, port of `src/microtonal/*` | Existing tests plus the new tests pass; the 12-TET response is byte-identical to today's |
| **Wed 26** | Frontend: `SynthNote.cents` → `oscillator.detune`. Add a tuning toggle, an A/B button and a per-degree slider (advanced). Draw the piano roll at fractional height. MIDI download uses the tuned file, and WAV export inherits `detune`. | `audio.ts`, `App.tsx`, `components.tsx`, `api.ts` | Vitest plus one Playwright test that measures `detune` (as in the prototype) |
| **Thu 27** | Listening check: 3–5 people, at least one Arabic-music-trained (Aya), comparing the `*_AB_12tet_then_maqam.wav` files. Record which version sounds more idiomatic and any notes that sound wrong. Ask the expert questions in section 8. Adjust default offsets only on that evidence. | `models/microtonal_prototype/examples/` | Short written result in this document |
| **Fri 28** | Report, poster and README: the audit finding (microtones lost at transcription), what Option A does and does not do, and listening results. Update `LIMITATIONS` in `service.py`. | docs | |
| Sat 29 – Sun 30 | Buffer. Optional: the guitar sampler in the browser, or the oud-like synth as a second instrument clearly labelled "synthetic". | | |

**Not before the deadline:** Options B and C, real oud samples (licence curation), HMM jins
tracking, empirical offset calibration from ORD-CC32 or MaqamNet, and honouring upload bends.

---

## 7. How to listen to the examples

All files are in `models/microtonal_prototype/examples/<example>/`. Every 12-TET/maqam pair
uses the same notes, rhythm, instrument, excitation and gain; only the half-flat degrees move.

1. **Fastest:** open these in any audio player and listen through headphones. Each one plays
   the 12-TET version, then 1.5 s of silence, then the maqam version.
   - `generated_rast_task03/guitar_AB_12tet_then_maqam.wav`: listen for E and the rising B,
     densest at about 7–11 s. The continuation starts at 10.9 s, with more changes at 15.9–19 s.
     The maqam version starts 21.8 s into the guitar file (22.1 s in the `oudlike_` file).
   - `generated_bayati_task02_lstm_v1/guitar_AB_12tet_then_maqam.wav`: the continuation starts
     at 7.9 s, and its E's at 9.4 s and 10.9–12.3 s are lowered.
   - `context_demo_rast/guitar_AB_12tet_then_maqam.wav`: a scale up and down, then an F♯ phrase
     where E stays, then an E♭ phrase that stays.
   - `context_demo_bayati/guitar_AB_12tet_then_maqam.wav`
   - The same files with `oudlike_` instead of `guitar_` use the synthetic plucked string.
2. **Separate files for blind comparison:** `guitar_12tet.wav` and `guitar_maqam.wav` (or the
   `oudlike_` pair). Ask a listener which sounds more like Rast or Bayati without telling them
   which is which.
3. **Interactive page:** open `prototypes/microtonal/index.html` in Chrome or Edge (double-click;
   no server needed).
   - Pick an example, then press **Play 12-TET, then maqam**.
   - Move the sliders (for example, try Rast III at −35 ¢) and toggle the guard.
   - **Export MIDI** writes a pitch-bend file that you can open in a DAW.
4. **Check what changed:** `notes.csv` in each example folder lists every note's degree, cents
   and reason.
5. **MIDI in a DAW or GM player:** open `maqam_pitchbend.mid` (and `12tet.mid` to compare). The
   player must honour pitch bend and RPN 0. Most DAWs and GM soft-synths do. I did not test
   individual hardware or OS players; the files were verified with `mido` and `@tonejs/midi`.

Rebuild everything: `python -m src.microtonal.build_examples`. Tests:
`python -m pytest tests/test_microtonal.py`. Dataset audit: `python -m src.microtonal.dataset_audit`.

---

## 8. Limitations and questions for an Arabic music expert

- The offsets are theoretical medians, not measurements of the Rami/Johnny performers.
  Contemporary practice often places segāh somewhat higher than an exact quarter tone and
  varies by region; the sliders exist for this reason.
- The guard cannot detect modulations without a foreign key (Rast ↔ ʿAjam on C).
- Bayati B natural (+9, 6% of Bayati notes) is left at 12-TET; it may be a half-flat (jins
  Rast on nawā).
- The fixed tonic references (C4 for Rast, D4 for Bayati) are inherited from v1/v3. A
  transposed upload depends on the user's tonic choice.
- The oud-like synth is a physical-model approximation, not an oud.

**Questions for the expert:**

1. Are −46/−50 ¢ (Rast E, B) and −50 ¢ (Bayati E) acceptable defaults for Levantine
   oud/qanun taqāsīm, or should segāh be higher (for example −35 to −40 ¢)?
2. In these Bayati recordings, is the frequent B natural (+9) a B half-flat (Rast on G)?
3. Are there common modulations in these performances that use no accidental, which the guard
   cannot see?
4. Does the oud-like synth help or hurt judgments of authenticity compared with the guitar?

## Sources

- DiArMaqAr: <https://diarmaqar.net/en>, API docs <https://diarmaqar.net/docs/>, repository
  <https://github.com/Music-Intelligence-Lab/DiArMaqAr>
- Tanghīm: <https://github.com/Music-Intelligence-Lab/tanghim>; CDM article
  <https://cdm.link/digital-arabic-maqam-archive-and-open-source-midi-plug-in/>
- MaqamNet: <https://github.com/Music-Intelligence-Lab/maqamnet>
- ORD-CC32: <https://www.arxiv.org/abs/2506.14503>
- tomato (CompMusic): <https://repositori.upf.edu/items/45f80fc4-489b-4611-a854-b9da87ac56a7>
- Cent-based maqām intonation study: <https://dergipark.org.tr/en/pub/rastmd/article/1932527>
- FreePats Spanish classical guitar (CC0): <http://freepats.zenvoid.org/Guitar/acoustic-guitar.html>
- Free SFZ catalogues checked for an oud: <https://sfzinstruments.github.io>,
  <https://versilian-studios.com/vsco-community/>, <https://github.com/sgossner/VCSL>
