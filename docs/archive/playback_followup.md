# Playback follow-up: duration calibration, note cuts and continuation coherence

This is a local playback/decoding investigation. No model was retrained, no
preprocessing export or frozen task was rewritten, and no BLEU, GUI or final-test
evaluation was performed. Existing samples, models and exact human benchmarks
remain unchanged. New files are under ignored `models/playback_duration_v1/`
and `models/playback_generation_v1/`.

## 1. Why timing and articulation are lost

The frozen note edges span approximately 0.025-0.944 seconds. Encoding clips
every duration above the final edge into `d8`, whose legacy geometric centre is
0.752134 seconds. Thus a 1.28-second event and a 2.21-second event have the same
token and legacy playback length. The code stores true source seconds next to
tokens, but generated music has no such source seconds to look up.

Rests use geometric centres of fixed ranges: `r1` becomes 0.300 s and `r2`
0.670820 s. Every BREAK becomes 1.5 s regardless of its source pause. Not every
rest is underestimated: some sources are shorter than these centres. Gaps of
at most 0.2 s were absorbed into note/IOI duration during preprocessing; a
decoder cannot reconstruct their original separation from the token alone.
Monophonic preprocessing also cuts source overlaps at the following onset.

The selected Rast excerpt has 12 of 30 retained source gates shortened for
monophony, totalling 1.316 s of removed overlap. Legacy decoding shortens 12
gates by over 30 ms compared with source sounding lengths. Bayati has one
monophony cut, about 23 ms, in the selected excerpt. These are distinct from
MIDI-format faults and from the sampler's note-off envelope.

## 2. Training-only deterministic calibration

`src/duration_decoder.py` fits one value per maqam and duration class: eight
note bins, two rest classes, and BREAK. There are 22 scalar values. Pitch,
source identity, validation durations and future events do not enter decoding.
Training IDs must match the frozen model's 139 authorized performances; held-out
performances are rejected. Missing classes fall back to the legacy decoder.

Two simple candidates were investigated: arithmetic means and medians of true
training event durations. An initial mean-profile validation check helped long
notes but worsened average window-duration error. A reproducible five-fold
comparison within the training performances selected the median rule before
the final validation comparison. No validation/test durations fit a scalar or
select the rule. The exploratory validation use means this is not a preregistered
confirmatory experiment.

The internal criterion is equal-performance mean absolute duration error for
non-overlapping 32-event training windows. These folds do not change the frozen
train/validation/test dataset or its membership.

| Training-only cross-validation | Window-duration MAE |
|---|---:|
| Legacy centres | 0.581076 s |
| Conditional means | 0.573532 s |
| Conditional medians, selected | 0.522219 s |

Medians minimize within-class absolute event error and resist extreme tails.
The final values use all 139 training performances. Examples:

| Class | Legacy | Rast median | Bayati median |
|---|---:|---:|---:|
| d8 | 0.752134 s | 1.037500 s | 1.087963 s |
| r1 | 0.300000 s | 0.256250 s | 0.256250 s |
| r2 | 0.670820 s | 0.634375 s | 0.636575 s |
| BREAK | 1.500000 s | 1.669271 s | 1.809318 s |

The profile, counts, training IDs, duration-input fingerprint, vocabulary hash,
cross-validation folds and all validation measurements are saved in the local
duration report. The new decoder is opt-in; all legacy defaults are retained.

## 3. Validation fidelity and regressions

All 106 frozen validation tasks are measured at both horizons. Targets are the
stored original pre-quantization event seconds, which describe the monophonic
source onset timeline. These timings are not a unique correct rhythm for newly
generated melodies. Event-level evaluation covers all 11,815 validation events,
excluding the 20 EOS targets. Test targets are never measured.

| Maqam | Horizon | Legacy duration MAE | Median-decoder MAE |
|---|---:|---:|---:|
| Both | 16 | 0.214597 s | 0.185298 s |
| Both | 32 | 0.354398 s | 0.305318 s |
| Rast | 16 | 0.248982 s | 0.200292 s |
| Rast | 32 | 0.329944 s | 0.265389 s |
| Bayati | 16 | 0.177514 s | 0.169128 s |
| Bayati | 32 | 0.380770 s | 0.348379 s |

| Event subset | Count | Legacy MAE | Median-decoder MAE |
|---|---:|---:|---:|
| Rast clipped long notes (> upper edge) | 44 | 0.791307 s | 0.523750 s |
| Bayati clipped long notes | 44 | 1.036508 s | 0.741919 s |
| Rast rests | 202 | 0.082523 s | 0.076141 s |
| Bayati rests | 234 | 0.082793 s | 0.078201 s |
| Both BREAKs | 107 | 0.699203 s | 0.681174 s |

Mean retained-note onset error falls from 0.206072 to 0.181556 s for 32-event
tasks. Equal-performance duration-error changes are also reported. A paired
2,000-resample bootstrap keeps every performance's tasks together. For the
equal-performance new-minus-old MAE, the 95% interval is [-0.0533, -0.0072] s
at 16 events and [-0.0774, +0.0036] s at 32 events. The latter includes zero;
average improvement is descriptive, with uncertainty across only 20 performances.

Individual examples can worsen:

| Highlighted human continuation | Exact source | Legacy reconstruction | Calibrated reconstruction |
|---|---:|---:|---:|
| Rast `0202:cut00036` | 11.977 s | 7.648 s | 8.511 s |
| Bayati `0461:cut00054` | 8.623 s | 8.425 s | 8.247 s |

Rast remains substantially too short; Bayati's selected reconstruction becomes
less accurate despite the improved aggregate Bayati validation score. This is
not a uniform slowing preset. In particular rest medians can be shorter.

Unchanged generated-token playback also changes in mixed directions:

| Saved model continuation | Legacy | Calibrated |
|---|---:|---:|
| Rast n-gram | 5.839 s | 6.214 s |
| Rast LSTM | 7.214 s | 8.168 s |
| Bayati n-gram | 4.242 s | 4.125 s |
| Bayati LSTM | 4.906 s | 4.662 s |

Generated continuations do not have a unique correct duration, so these are
playback differences, not evidence of improved generated rhythm or coherence.
Both exact human WAV/MIDI benchmarks are copied byte-for-byte from the previous
package. Every old/new model pair uses the same exact source-timed prompt,
instrument, loudness policy and presentation gap. Quantized reconstructions
are diagnostic measurements, never replacements for the human benchmark.

## 4. MIDI and sample-release audit

`src/continuation_diagnostics.py` inspected 18 existing LSTM MIDI files. There
were zero overlapping continuation MIDI intervals, active-note retriggers,
zero/negative-length notes, unmatched note-offs, or dangling note-ons. Valid
same-pitch rearticulations are counted separately. The original human source
legitimately contains note overlaps and cluster notes.

Monophonic MIDI does not imply non-overlapping sound. At note-off, the sampler
allows the previous recorded guitar voice to decay while later notes begin.
For the selected Rast LSTM continuation, the estimated peak scheduled voices
are 3, 5 and 17 at 30, 150 and 1500 ms release. These are upper bounds on
potential voice overlap, not measured audible polyphony.

The 30 ms release is rapid damping, 50 times shorter than the bank's original
1.5 s. An isolated note has no remaining sample energy 40-90 ms after note-off
at 30 ms release, while the longer releases still ring. The linear fade ends
at zero, so this is not a zero-length MIDI note or evidence of a hard digital
click. Longer release can soften the cutoff impression but can blur rests and
increase apparent overlap; it is not automatically preferable.

The sampler now allocates the full tail for longer-release experiments rather
than clipping them with a 100 ms output buffer. The 30 ms default and old WAVs
remain unchanged. Twelve continuation-only release comparisons use the same
Rast source, legacy reference, calibrated reference and calibrated LSTM at
30/150/1500 ms. No presentation pause is inserted in these files.

Full-context WAVs deliberately insert a 1-second presentation pause after a
sampler tail. REST/BREAK tokens and original pauses are musical silence; they
are not that artificial separator. Continuation-only files have no separator.

## 5. Coherence and controlled sampling

The two previously heard LSTM examples have boundary jumps of only 2 semitones
(Rast) and 3 (Bayati), so excessive first jumps do not explain their disconnection.
The Rast n-gram boundary jump is an octave. Repeated pitch four-gram share is
zero in these two saved LSTM examples, versus 16.67% in the Bayati human control.
Shorter motifs and repeated duration-bin patterns are reported separately;
counts alone cannot establish whether a musical pattern is unnatural.

Patterns present in the symbolic stream originate in generation, not sample
release. The duration decoder preserves the pitch/token pattern exactly. No
repetition was deleted from a saved sequence, and no MIDI repair or audio
de-looping was applied.

Three predefined alternatives were tested on every validation task at both
horizons and seeds 42/43. The seed-42 baseline is the unchanged saved generation.

- Temperature 0.8; no other change.
- Nucleus top-p 0.9 at temperature 1.0, including the probability-crossing token.
- Mild guard at temperature 1.0: prompt register plus/minus one octave, and a
  log(1.15) penalty on token IDs seen in the last eight events. This changes
  sampling probabilities, not output editing; it can suppress legitimate music.

There are 1,696 generated/sample records, with task/sample-weighted and
equal-performance summaries split by maqam and Rami/Johnny dataset group.
Paired bootstrap intervals resample performances, not overlapping examples.

| 32 events, equal performance, two seeds | Octave leaps | Repeated token 4-grams | Pitch 4-grams | Outside prompt register | Notes/s |
|---|---:|---:|---:|---:|---:|
| Baseline T=1 | 4.55% | 0.59% | 9.30% | 17.59% | 6.60 |
| T=0.8 | 3.33% | 2.35% | 16.23% | 17.66% | 7.24 |
| Top-p=0.9 | 3.05% | 1.38% | 15.12% | 15.43% | 7.18 |
| Mild guard | 4.00% | 0.45% | 8.98% | 17.72% | 6.59 |

Lower temperature/top-p reduce large leaps but increase repetition and make
continuations shorter and denser. For the mild guard the main paired bootstrap
intervals span zero; there is no robust improvement demonstrated. None is
promoted as more coherent. Five listening tasks were chosen before generation:
one bend-free source per maqam/group plus the previous diagnostic examples.
All compared continuations are provided, not a selected attractive output.

The original and real-token controls preserve human melodic ordering and sound
relatively similar according to the user's listening. Together with valid LSTM
MIDI, this makes generation the leading explanation for disconnected melody.
Release and timing representation also contribute. Statistical proxies cannot
replace musical listening judgments, and no musician responses are fabricated.

## 6. Artifacts, reproduction, and unchanged inputs

- `models/playback_duration_v1/LISTENING_GUIDE.md`: exact human benchmarks and
  old/calibrated LSTM and n-gram comparisons; 10 WAV/MIDI pairs.
- `models/playback_duration_v1/decoder_profile.json`: training-only scalar
  profile, training IDs/counts and vocabulary/input fingerprints.
- `models/playback_duration_v1/report.json`: CV, event/window validation errors,
  per-task measurements and performance bootstrap intervals.
- `models/playback_generation_v1/LISTENING_GUIDE.md`: continuation-only source
  and sampling comparisons, release ablation and additional reference controls.
- `models/playback_generation_v1/CONTINUATION_FINDINGS.md`: actual MIDI,
  truncation, release, repetition, silence and boundary findings.
- Generation records, settings/seeds, preselected listening plan, MIDI audit
  and model/input hashes are saved beside those guides.

```bash
python -m src.duration_playback_diagnostics
python -m src.continuation_diagnostics
python -m unittest discover -s tests -v
```

Verification: all **93 tests passed in 50.288 s**. Hash checks confirmed 242
protected original inputs/samples and 267 inputs including the duration package
unchanged. All 212 saved seed-42 baselines match exactly. Twenty newly rendered
model MIDI files also have zero audited note-event faults. All 51 new WAVs are
nonempty mono 44.1 kHz/16-bit files below the declared peak ceiling. The full
check result is saved as `models/playback_generation_v1/final_verification.json`.

The second command performs inference only, across the fixed small comparison;
it does not fit or train the LSTM. The existing CC0 FreePats guitar bank is
reused, not an authentic oud library. Quarter-tone tuning remains absent.

Changed code is limited to the opt-in duration callback and complete release
tails in `src/playback.py`, new `src/duration_decoder.py`,
`src/duration_playback_diagnostics.py`, `src/continuation_diagnostics.py`, their
tests, this document, a README pointer and ignored output paths. No previous
notebook, source corpus, frozen config/vocabulary/bin, model checkpoint, existing
sample, or model implementation was rewritten.

A revised duration representation is justified if precise rhythm/articulation
is required: a decoder cannot identify which individual long note or short gap
was lost. Retraining on unchanged tokens cannot recover that information. New
training or architecture choices for coherence need separate validation and
expert review; no large training experiment is started here.
