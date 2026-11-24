# MAQAM AI

## Phase 2 — working studio and validation diagnostics

The local studio (`app/`) now continues an uploaded monophonic MIDI melody with
the trained models. `src/inference.py` converts uploads with the same functions
and frozen vocabulary as Notebook 04. `src/generation.py` is the single decoder
shared by diagnostics and the website; with default settings it reproduces the
saved Notebook 06 generations exactly. Results, settings, limitations and exact
commands are in [the Phase 2 report](phase2_report.md). Tuning, tonic and
duration findings are in
[maqam_tuning_and_representation.md](maqam_tuning_and_representation.md).
Setup for the website is in [the application guide](../../app/README.md).

Frozen splits, `configs/taqasim_v1`, `data/processed/taqasim_v1`,
`models/lstm_v1` and `models/ngram_v1` are unchanged. New experiments live in
versioned, git-ignored folders under `models/`. No final test-set evaluation has
been run.

## Phase 3 — taqasim_v3 (prepared for Colab, not yet trained)

`src/v3/` implements a new, versioned representation:
- separate pitch and duration tokens, with 16 duration bins up to 3.3 s and a
  legato/detached flag;
- rest and phrase-break lengths;
- causal tempo conditioning, time-stretch augmentation and balanced sampling;
- exclusion of the three tonic-conflict Bayati training files.

It is GPU-ready, with resumable training via `notebooks/07_colab_training.ipynb`. It is
built from the frozen v1 export, reuses the v1 split identities, and never includes test
performances. v1/v2 checkpoints and the website default are unchanged.

Start with [OVERNIGHT_HANDOVER.md](OVERNIGHT_HANDOVER.md) for the exact steps. The design,
the Bayati audit and the pre-registered evaluation rules are in
[docs/v3_experiment.md](../v3_experiment.md).

## Project Overview

MAQAM AI is an AI-assisted Arabic music co-composer under development. The intended workflow lets users provide an unfinished MIDI melody and select a maqam to generate melodic continuations.

## Research Objective

Compare an n-gram baseline against an LSTM model for maqam-aware symbolic music generation.

## Team

Zahraa Jouny and Aya Al Daouk — American University of Beirut (AUB), EECE 490.

## Planned Features

The following features are planned and are not yet implemented:

- MIDI melody input.
- Maqam selection.
- Multiple generated continuations.
- Playback of melodies and continuations.
- MIDI export.

## Current Progress

Dataset exploration is completed in [Notebook 01](../../notebooks/01_data_exploration.ipynb). [Notebook 02](../../notebooks/02_data_preprocessing.ipynb) completes preprocessing for the initial Rast/Bayati oud prototype: audited cleaning, exact deduplication, relative event tokenization, reproducible phrase-level splits, and next-event examples. [Notebook 03](../../notebooks/03_taqasim_exploration.ipynb) adds read-only exploration of the Taq?s?m MIDI corpus without changing the AMICOR pipeline. [Notebook 04](../../notebooks/04_taqasim_preprocessing.ipynb) preprocesses the Rast/Bayati Taqāsīm performances into the frozen `taqasim_v1` dataset, now the primary training data. [Notebook 05](../../notebooks/05_ngram_baseline.ipynb) trains and validates the maqam-conditioned n-gram baseline. [Notebook 06](../../notebooks/06_lstm_training.ipynb) trains a shared maqam-conditioned LSTM and compares it on the same frozen validation targets and continuation prompts. BLEU evaluation and the interface remain next steps.

The processed selection contains 984 Bayati and 996 Rast labelled phrases after removing 10 extra within-maqam duplicate occurrences. One symbolic string is shared across labels; both records stay in the same split. Training/validation/test contain 1,584/198/198 phrases and 50,797/6,407/6,193 next-event examples. These overlapping examples are not independent melodies.

## Dataset

This project uses **AMICOR (Arabic Music Improvisation Corpus for Research)**, available from the [official AMICOR GitHub repository](https://github.com/FadiGhawanmeh/AMICOR). Attribution: F. Al-Ghawanmeh, A. Jensenius, and K. Smaïli, *Arab Music Improvisation Corpus for Research (AMICOR): Development and Machine Translation Experiments*, as identified in the source repository.

Notebook 01 explores the clean text corpus and maqam-separated text files containing paired vocal and oud phrases. Letters `a–g` encode scale degrees, and numbers `1–8` encode quantized duration categories. These text representations are not MIDI files.

## Dataset Findings

Notebook 01 reports the following exploration results:

| Metric | Count |
|---|---:|
| Maqams | 8 |
| Original vocal–oud phrase pairs | 6,976 |
| Nonempty musical sequences | 13,935 |
| Structurally valid sequences | 13,737 |
| Nonempty sequences requiring investigation | 198 |
| Empty vocal slots | 17 |

The eight maqams are Ajam, Bayati, Hijaz, Huzam, Kurd, Nahawand, Rast, and Saba. Structural validity means that a sequence follows the notebook's expected scale-degree/duration-pair format; it does not establish musical correctness. Validation failures require investigation before correction or exclusion.

These are descriptive exploration counts, **not independent training sample counts**. Each original pair has a vocal slot and an oud slot; 17 vocal slots are empty. The maqam-separated files also contain `[NewSentence]` separators, which are not musical sequences. Preprocessing must preserve phrase boundaries, maqam labels, and original pair positions to avoid shifting vocal–oud alignment.

## Repository Structure

| Path | Purpose |
|---|---|
| `notebooks/` | Dataset exploration and executed preprocessing methodology/results. |
| `configs/maqam_v1/test_freeze.json` | Version-controlled original test phrase IDs, maqam labels, and SHA-256 hashes of normalized content. |
| `configs/taqasim_v1/` | Version-controlled Taqāsīm validation/test performance membership (`split_freeze.json`) and frozen continuation tasks (`continuation_tasks.json`). |
| `src/` | AMICOR preprocessing in `preprocessing.py`; read-only Taq?s?m exploration helpers in `taqasim.py`; Taqāsīm preprocessing in `taqasim_preprocessing.py`; n-gram baseline in `ngram.py`; shared LSTM in `lstm_model.py` and training/validation helpers in `lstm_training.py`. |
| `data/` | Local datasets; downloaded archives and extracted files are stored in `data/raw/`. Raw and processed data are ignored by Git. |
| `models/` | Trained models and checkpoints (ignored by Git); `models/ngram_v1/` holds the n-gram baseline; `models/lstm_v1/` holds local LSTM weights, history, metrics, curves and paired MIDI samples. |
| `app/` | Reserved for the planned user interface. |
| `tests/` | Symbolic representation, split, provenance, export, and reproducibility checks. |

## Installation and Setup

Use Python 3.9 or later, Git, and VS Code with the Python and Jupyter extensions.

1. Clone the repository and create a virtual environment:

   ```powershell
   git clone https://github.com/Zahraa0610/MAQAM_AI.git
   cd MAQAM_AI
   python -m venv .venv
   ```

2. Install dependencies using the virtual environment's Python. On Windows:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   On macOS or Linux:

   ```bash
   .venv/bin/python -m pip install -r requirements.txt
   ```

3. Install an external utility compatible with the dataset's RAR archive, such as 7-Zip with RAR support on Windows, `unrar` on Linux, or `unar` on macOS. Make the utility available on `PATH`; the notebook also detects standard Windows 7-Zip installation folders. The Python package `rarfile` alone does not provide extraction support.

4. Open the repository folder in VS Code, open `notebooks/01_data_exploration.ipynb`, and select `.venv` as the notebook kernel. Run all cells in order. The notebook supports a working directory at the repository root or in `notebooks/`.

The first run requires internet access to download the dataset into `data/raw/`. Subsequent runs reuse existing downloads and verified extracted files. See the notebook's setup notes for extraction troubleshooting.

After Notebook 01, run Notebook 02 with the same kernel. Alternatively, from the repository root:

```bash
python -m src.preprocessing
python -m unittest discover -s tests -v
```

The pipeline reads local extracted files and writes `data/processed/maqam_v1/` (ignored by Git). Exports include source slots, cleaned phrases, split-specific phrases and examples, vocabulary, an exclusion/duplicate audit, summary, raw hashes, and artifact hashes. AMICOR fingerprinting covers `amicor_by_maqam.rar`, `amicor_clean_corpus.zip`, and all `*_FullCorpus_*.txt` sources under `amicor_maqam_extracted/`, including out-of-scope maqams and instruments. Other datasets under `data/raw/` do not affect its provenance metadata. All raw files remain unchanged. The two irregular Rast oud phrases are excluded from the prototype; 196 irregular Nahawand sequences remain outside scope, and all 17 empty vocal slots remain indexed.

Splits use seed 42, group complete normalized phrases across maqam labels, and balance approximate 80/10/10 per-maqam targets before creating windows. Contexts contain 1–16 relative events; four one-event phrases yield no examples. Vocabulary IDs enumerate the fixed 56 degree–duration combinations, with 0 reserved for padding; no preprocessing parameters are learned from held-out data. `configs/maqam_v1/test_freeze.json` preserves the original 198 test phrase IDs, maqam labels, and normalized-content SHA-256 hashes. Every pipeline run (including `export=False`) requires this tracked manifest and rejects changes to the seed, test membership, labels, or content before writing artifacts; the 1,584/198/198 phrase counts are also enforced. Missing or unreadable manifests fail closed, including on a fresh checkout with no processed outputs. The pipeline never creates or updates the tracked manifest; intentional dataset revisions require a separately reviewed version. The ignored output `test_freeze.json` remains an export copy and an additional rerun check. Archive the ignored version directory when sharing an experiment; reserve test evaluation for final model assessment. Exact matching does not detect near duplicates or establish performer/recording independence.

For Google Colab, clone/upload the repository, install `requirements.txt`, change to the checkout root, and run Notebooks 01 then 02. Persist the checkout or copy exported artifacts before the temporary runtime is discarded. `nbclient` supports automated notebook execution; interactive VS Code execution uses `ipykernel`.

## Notebook 03: Taq?s?m Exploration

[Notebook 03](../../notebooks/03_taqasim_exploration.ipynb) reads the original MIDI ZIP directly and measures inventory, notes, timing, pitch, overlap, and duplicate similarity. It creates no processed Taq?s?m dataset, splits, or training examples; all exclusion and split discussions are previews in memory. AMICOR remains the existing frozen `maqam_v1` experiment with 1,584/198/198 phrases.

Source: [FadiGhawanmeh/TaqasimDataset](https://github.com/FadiGhawanmeh/TaqasimDataset), pinned to commit `95877b9`, archive `All taqasim MIDI files.zip`. Attribution: Fadi Al-Ghawanmeh, Alexander Refsum Jensenius, and Kamel Sma?li, [*How can machine translation help generate Arab melodic improvisation?*](https://aclanthology.org/2023.eamt-1.38/), EAMT 2023, pp. 385?392. The repository requests citation and provides no explicit dataset license; academic-use permission remains to be confirmed.

Install the merged `requirements.txt` (including explicit `numpy`, `mido`, and `matplotlib`) and run all cells with the local Python kernel. The notebook supports the repository root or `notebooks/` as its working directory, with optional `MAQAM_AI_ROOT`. Its first run downloads about 2.9 MB to ignored `data/raw/taqasim/taqasim_midi.zip`. Before inventory or note analysis, it requires SHA-256 `1fbe826a5e3c01407b997645e7901adae4c753e444a922815fa9f50598d989c6` and checks ZIP integrity. The archive is never extracted or edited.

Counts must be read at their stated stage:

| Stage | Files | Extracted notes |
|---|---:|---:|
| Raw MIDI archive members | 719 | Unknown for the unparseable member |
| Parsed, including empty/anomalous files and duplicate copies | 718 | 434,832 |
| Parsed, byte-unique only; quality issues remain | 717 | 434,554 |
| Parsed, note-signature-unique; quality issues remain | 716 | 434,338 |
| Quality-screened only (empty and anomalous excluded; copies included) | 716 | 428,655 |
| Quality-screened and duplicate-screened exploration view | 714 | 428,161 |
| Rast/Bayati screened exploration view | 179 (90 Rast, 89 Bayati) | 108,866 |

The 434,832 extracted notes and about 22.1 played hours describe **all 718 parsed files**, before quality or duplicate screening. One autosave is unparseable, one Ajam file is empty, and Hijaz oud `28.mid` is anomalously dense (6,177 notes, up to 16 simultaneous notes). There is one byte-identical pair, another note-signature-identical pair in Bayati, and a partially overlapping Ajam pair. Note signatures compare rounded onsets and pitch, not all performance attributes; interval 8-gram similarity is a heuristic, not proof of independence.

**Unresolved paper discrepancy:** Table 8 reports 717 improvisations, 22.09 hours, and **631,201 notes**; our parser measures **434,832 notes in 718 parsed files**. Different counting methods or source versions are possible explanations, not established facts. Matching the paper's 717 after byte deduplication does not establish that it used the same files or explain the note discrepancy.

The screened Rast/Bayati view would yield 108,687 next-event positions (1.71? AMICOR?s 63,397); these are hypothetical counts, not generated training examples.

The archive spans nine maqams, two folder-labelled performer sets, and five instrument labels. Sikah appears only in Rami and Huzam only in Johnny. Rami contributes roughly 84% of the screened Rast/Bayati notes. Files are mostly single-note-track melodies with frequent short legato overlaps and occasional simultaneous onsets; template time signatures and onsets provide no basis for assuming metrical phrasing. Pitch-class usage suggests natural MIDI keys may substitute for half-flat degrees, but intended tuning is not recoverable from these counts alone and needs expert confirmation.

Open decisions include exclusion review, duplicate grouping, monophonic cluster handling, pitch and tuning representation, training-only duration bins, rest-based segmentation, and performance-level versus held-out-performer evaluation. Overlapping windows would not be independent performances. No Taq?s?m preprocessing, final split selection, or training has started.

## Notebook 04: Taqāsīm Preprocessing

[Notebook 04](../../notebooks/04_taqasim_preprocessing.ipynb) applies the reviewed preprocessing decisions to the Rast and Bayati performances and writes `data/processed/taqasim_v1/` (ignored by Git). AMICOR `maqam_v1` is unchanged. *Rami* and *Johnny* are treated as folder-labelled **dataset groups**, not verified individual performers.

| Decision | Choice |
|---|---|
| Monophony | Longest note per 10 ms onset cluster (deterministic tie-breaks); overlaps cut at the next onset; onsets and pitches never moved |
| Time and silence | Seconds, onset to onset, no bars; `REST` for silences over 0.2 s, `<BREAK>` over 1.0 s |
| Duration tokens | 8 log-spaced bins between the 1st and 99th percentiles of training durations; 2 rest bins |
| Pitch | Semitones from a tonic reference (Rast C4 = 60, Bayati D4 = 62) |
| Leakage control | Duplicates excluded; performances sharing a non-trivial 32-interval passage grouped and kept in train |
| Split | One test and one validation performance per maqam × dataset group × instrument cell (seed 42) |
| Evaluation tasks | 32-event prompts with 16- and 32-event continuations, at most 6 per held-out performance |

| Result | Value |
|---|---|
| Retained performances | 179 (Rast 90, Bayati 89; Rami 101, Johnny 78) |
| Exclusions | Unparseable autosave, empty file, anomalous Hijaz oud `28.mid`, two Bayati/Johnny copies |
| Notes | 108,866 source → 107,723 kept (1.05% dropped in clusters) |
| Train / validation / test performances | 139 / 20 / 20 |
| Next-token examples | 90,571 / 11,835 / 10,361 |
| Vocabulary | 374 tokens |
| Frozen continuation tasks | 106 validation, 100 test (20-task listening subset) |

The source-note index, original onset, offset, pitch and velocity are kept next to every quantized event. Every source note has an audit row. Duration decoding is approximate: for in-range values the decoded/true ratio is at most ×1.255.

Tonic evidence (final note plus pitch-class profile) supports the reference for most performances. Three Rami Bayati training files conflict, and 18 of 51 Rami Bayati files do not end on D, so the unlabelled Rami tonic remains an assumption awaiting expert review.

Related-passage flags are a heuristic: no flag does not prove independence. No model is trained and no BLEU is computed.

The validation/test manifests and the tasks are created **once**, after review:

```bash
python -m src.taqasim_preprocessing --init-freeze   # refuses to overwrite existing manifests
python -m src.taqasim_preprocessing                 # verifies the manifests, then exports
python -m unittest discover -s tests -v
```

Every run fails closed if a manifest is missing or differs from the recomputed result. A dataset revision requires a new version directory.

## Notebook 05: N-gram Baseline

[Notebook 05](../../notebooks/05_ngram_baseline.ipynb) trains an interpolated Kneser–Ney n-gram model (`src/ngram.py`) on the frozen `taqasim_v1` data. It uses the 374-token vocabulary, the 139 training performances (90,571 next-event targets) and separate Rast and Bayati models. `fit()` rejects validation or test performances.

- **Order selection:** orders 1–6 were compared on 11,835 validation targets. Order 4 was selected with the one-standard-error rule (performance-level bootstrap); order 6 is lowest by only 0.0018 nats.
- **Test set:** not evaluated.

| Validation, order 4 | Cross-entropy (bits/event) | Perplexity | Accuracy | Top-5 |
|---|---:|---:|---:|---:|
| Bayati | 4.844 | 28.7 | 22.1% | 55.0% |
| Rast | 4.483 | 22.4 | 23.6% | 58.6% |
| Both | 4.698 | 26.0 | 22.7% | 56.4% |

Perplexity is over every validation next-event target (all events plus one `<EOS>` per performance). Johnny performances score 0.65–0.77 bits worse than Rami. Without smoothing, 67% of validation events would get probability 0 at order 4.

**Generation.** Continuations of 16 and 32 events are generated for the 106 frozen validation tasks:
- Sampling is seeded per task at temperature 1.0.
- `<PAD>`, `<BOS>`, `UNK` pitches, consecutive silences and (for fixed-length tasks) `<EOS>` are blocked.
- Duration statistics are close to the real continuations, but the pitch range is wider; greedy decoding loops.

These are descriptive checks, not a quality judgement. Models, metadata, sample token sequences and 12-tone MIDI renderings are saved in `models/ngram_v1/` (ignored by Git).

## Notebook 06: Shared Maqam-Conditioned LSTM

[Notebook 06](../../notebooks/06_lstm_training.ipynb) trains a PyTorch LSTM from the unchanged `taqasim_v1` exports. It verifies all export hashes and tracked manifests, checks the 90,571 training and 11,835 validation examples against their causal contexts, and independently refits the saved order-4 baseline to verify its predictions and reported results. Notebook 05's order-selection explanation is preserved: order 6 had slightly lower loss, and order 4 was selected under its documented one-standard-error rule.

The shared model has 64-dimensional token embeddings, an 8-dimensional maqam embedding concatenated at every input step, one causal 128-unit LSTM layer, and a 374-token projection: **175,622 parameters**. Each window has at most 64 events and starts with zero hidden state. Inputs are right-padded and the output at the last real input position is used; future targets and padding cannot affect it. PAD/BOS are excluded from prediction support for both models. EOS and UNK remain part of likelihood evaluation.

Preset training choices: AdamW (learning rate 0.001, weight decay 0.0001), dropout 0.2, batch size 256, gradient norm clipping at 1.0, seed 42, at most 16 epochs, and early stopping after three epochs without a 0.001-nat validation improvement. The strictly lowest-loss checkpoint is saved and restored. No hyperparameter sweep or test evaluation is performed. CPU and CUDA are supported; exact reproducibility across hardware or software versions is not guaranteed.

Metrics use the identical validation targets (including one EOS per performance), with teacher forcing. Tables report token weighting and equal-performance weighting, separately for Rast/Bayati and Rami/Johnny. Performance-averaged perplexity is the exponential of the equally averaged cross-entropy, not an arithmetic mean of perplexities. The baseline sees three past events and has separate models; the LSTM shares parameters and sees up to 64, so this comparison does not isolate the source of a gain or loss.

All 106 frozen validation prompts are sampled at temperature 1.0 and seed 42 for both 16- and 32-event continuations. The models share prompt-specific random streams and grammar safeguards; no register clamp is added. Fixed-length generation blocks EOS and records its probability; optional free generation stops at EOS. Invalid PAD/BOS/UNK events and consecutive silences are blocked only during generation. Descriptive diagnostics cover pitch range, unique pitches, leaps of at least 12 semitones (including the prompt boundary), repeated four-token patterns, note-duration bins, rests, breaks and excursions outside the prompt's register. These are not musical-quality scores or BLEU.

Run all Notebook 06 cells with the local Python kernel after installing the merged requirements (including `torch>=2.6`). Fresh runs train again by default. Set `MAQAM_LSTM_RESUME=1` to restore an epoch checkpoint, including optimizer, random streams, shuffling and early-stopping state. The measured integration run was interrupted by Jupyter's one-hour timeout after epoch 4 and recovered from its best weights with one explicit Adam/random-stream reset; its saved history and recovery checkpoint document this deviation. It is not claimed to be an uninterrupted run. Local artifacts under ignored `models/lstm_v1/` include `best.pt`, `history.json`, `loss_curves.png`, `report.json`, grouped validation metrics, all generated sequences, per-task diagnostics, and 24 paired MIDI files under `samples/` (reference/n-gram/LSTM for each maqam, dataset group and horizon). These render approximate bin-centre durations with ordinary 12-tone pitches; they do not implement correct Arabic microtonal tuning.

The notebook's final hash comparison proves raw datasets, processed exports, frozen manifests, previous notebooks and baseline artifacts did not change. Test targets are fingerprinted for integrity only, never predicted or scored. Existing tonic conflicts, dataset-group imbalance, uncertain performer identity, residual relatedness and the paper/extracted note-count discrepancy remain unresolved. Validation is used for checkpoint selection, so final test evaluation and listening review remain necessary.

Actual local run: **16 completed CPU epochs**, best **epoch 15**, **175,622 parameters**. The initial Jupyter timeout required a documented weight-only recovery and Adam reset after epoch 4. Epoch 16 slightly worsened validation while training loss fell; the earlier checkpoint was retained. The preset epoch cap was reached before the three-epoch patience rule fired. The best-epoch training/validation gap is about 0.585 bits/event. This is not an uninterrupted experiment.

| Combined validation | Bits/event | Perplexity | Top-1 | Top-5 |
|---|---:|---:|---:|---:|
| Order-4 n-gram, token weighted | 4.6985 | 25.96 | 22.74% | 56.43% |
| LSTM, token weighted | 4.1417 | 17.65 | 23.63% | 61.36% |
| Order-4 n-gram, equal-performance | 4.8754 | 29.35 | 21.43% | 53.68% |
| LSTM, equal-performance | 4.3434 | 20.30 | 22.06% | 58.40% |

| LSTM validation, token weighted | Bits/event | Perplexity | Top-1 | Top-5 |
|---|---:|---:|---:|---:|
| Bayati | 4.2100 | 18.51 | 23.96% | 60.72% |
| Rast | 4.0407 | 16.46 | 23.15% | 62.31% |
| Rami | 4.0059 | 16.07 | 25.07% | 63.62% |
| Johnny | 4.6018 | 24.28 | 18.75% | 53.71% |

All subgroup equal-performance metrics are in the executed notebook and local `validation_metrics.json`. Cross-entropy improves for both maqams and both groups, but accuracy does not improve uniformly: Rast token accuracy falls from 23.63% to 23.15%, and Johnny equal-performance accuracy falls slightly from 18.50% to 18.40%.

Across 106 sampled 32-event tasks, mean pitch range is 13.36 semitones for the LSTM, 20.36 for the n-gram and 11.54 for real continuations. Unique pitches are 7.42/11.31/7.22; octave-or-larger leap fractions are 3.85%/7.24%/4.90%; notes outside the prompt register are 17.27%/41.28%/19.12%. This supports improved register retention on validation, without proving musical quality. Generation starts with only the frozen 32-event prompt; earlier source history is not supplied.

**Repetition is still a problem under greedy decoding:** the targeted temperature-0 diagnostic gives 77.46% repeated four-token windows for the LSTM versus 73.55% for the n-gram. At temperature 1.0 those shares are only 0.39%/0.65%, versus 1.56% in real continuations; less repetition is not automatically more realistic music. The LSTM's sampled duration distribution is further from the references (32-event TVD 0.0508 versus 0.0225; 16-event TVD 0.1008 versus 0.0353), with too few rests and too many breaks. No sampling setting was selected using these diagnostics.

**Validation:** all 65 automated tests passed with `python -m unittest discover -s tests -v`; Notebook 06 completed with actual training and generation, plus an executed supplemental greedy check. All 91 protected input files remained byte-identical, including Notebooks 01-05, frozen configs, processed exports, raw sources and existing baseline artifacts. CPU was exercised; CUDA support remains untested locally. No frozen test targets were predicted or scored.

## Playback Diagnostics (before Notebook 07)

The next step is timing/playback diagnosis, not BLEU or retraining. Reusable rendering lives in `src/playback.py`, with the reproducible comparison driver `src/playback_diagnostics.py`. Existing `src.ngram.render_midi()` calls delegate to the shared code and remain byte-identical by default. New playback controls are explicit: `speed=1.0`, `0.85`, or `0.75`; `program=24` (zero-based General MIDI nylon guitar); and `legacy=False` for corrected trailing silence. Musical note times, rests and breaks all scale by `1/speed`, without transposing pitch or changing tokens. The original default deliberately retains its old end-of-track behavior for reproducibility.

The old files convert seconds to MIDI ticks correctly at 480 ticks/beat and 120 BPM. They do not contain an instrument program change, so the player chooses a sound, often piano. All token/model notes have velocity 80. Short source gaps of up to 0.2 seconds are already absorbed into held notes by the frozen representation; every BREAK decodes to an assumed 1.5 seconds. The old renderer also loses a final rest/break by not flushing pending time. The explicit corrected mode preserves it.

Two existing, bend-free, oud-labelled validation tasks are compared: Rast/Rami `taqasim:0202:cut00036` and Bayati/Johnny `taqasim:0461:cut00054`. The original-source variant uses actual source note onsets, offsets and velocities, including overlaps and notes dropped by preprocessing; only excerpt boundaries clip. All four variants use the same instrument and active-RMS normalization. These are source **MIDI** reconstructions, not original acoustic oud recordings.

| Continuation at speed 1.0 | Duration | Notes/s | Median IOI |
|---|---:|---:|---:|
| Rast original source | 11.977 s | 2.672 | 0.157 s |
| Rast token reference | 7.648 s | 3.923 | 0.193 s |
| Rast n-gram | 5.839 s | 5.309 | 0.122 s |
| Rast LSTM | 7.214 s | 4.159 | 0.122 s |
| Bayati original source | 8.623 s | 3.131 | 0.243 s |
| Bayati token reference | 8.425 s | 3.205 | 0.248 s |
| Bayati n-gram | 4.242 s | 7.307 | 0.122 s |
| Bayati LSTM | 4.906 s | 6.115 | 0.122 s |

**Timing distortion is not uniform.** Four Rast source events last 1.28-2.21 seconds but all map to `d8`, decoded as about 0.752 seconds. Its human reference becomes **36.15% shorter**, with retained-note onset MAE 2.719 seconds. Bayati loses **2.30%** of total duration (onset MAE 0.151 seconds), but original audible silence falls from 4.242 to 2.242 seconds as short gaps become legato time. Raw note counts include dropped clusters, overlaps and excerpt-boundary notes; they are distinct from retained token-note counts. The report decomposes duration errors into note/rest/break components.

The generated samples are shorter and denser still, with roughly 0.122-second median IOIs and fewer rests. Thus the rushed/robotic result has both representation and generation causes, plus missing dynamics and unspecified instrument selection. Slowing playback is a controlled listening aid, not a repair for quantization, model phrasing, register jumps or loops. No duration bins, source membership, model parameters or checkpoints were changed.

**Actual sound used:** [FreePats Spanish Classical Guitar 2019-06-18](https://freepats.zenvoid.org/Guitar/acoustic-guitar.html), recorded by roberto@zenvoid.org and published under CC0 1.0. No appropriate oud sample library was found locally. The WAVs are explicitly labelled sampled nylon-string **guitar**, not authentic oud. The downloaded SFZ/WAV bank and license are stored under ignored `models/playback_diagnostics/sound_library/`. A licensed oud multisample library plus a compatible sampler is still needed for an oud demo; ordinary 12-tone playback and missing quarter-tone tuning remain unresolved.

The small offline NumPy sampler implements this bank's no-loop PCM SFZ subset; it does not emulate a complete SFZ engine. It uses the bank's recorded key centres and a controlled 30 ms note-off release (instead of the bank's 1.5 seconds) to keep comparison silences clear. It adds no random humanization or pitch-bend tuning. Raw source velocities retain relative dynamics; reconstructed/model notes remain at 80. Active-sample RMS is matched to -20 dBFS with a -1 dBFS peak ceiling; this is not perceptual LUFS matching. Original and model tempi are not forcibly matched to each other.

After downloading and extracting the linked CC0 SFZ/WAV bank into that directory, reproduce locally with:

```bash
python -m src.playback_diagnostics
python -m unittest discover -s tests -v
```

The driver verifies the pinned Taqasim archive SHA-256, all exported artifact hashes and frozen task/provenance hashes. It reuses the saved temperature-1.0, seed-42 continuations without inference or training. Outputs are **24 WAVs and 24 MIDI files**: original, reconstructed reference, n-gram and LSTM for two maqams at three speeds. `LISTENING_GUIDE.md` links each WAV and states the continuation start time. Each WAV contains its prompt, a 100 ms sampler tail, exactly one second of digital silence, then the continuation; that presentation pause is separate from musical silence and is not speed-scaled. `report.json` contains full timing, silence lengths, reconstruction errors, loudness and source/library hashes. The copied license and all downloaded samples remain ignored by Git.

No Notebook 07, BLEU scores, listening-study responses, GUI or new training run were produced. Frozen validation/test tasks, preprocessing exports and trained model artifacts remain unchanged.

## Duration and Continuation Follow-up

The [playback follow-up report](playback_followup.md) documents training-only duration calibration, MIDI/release audits, and three controlled LSTM sampling alternatives. No generative model was retrained, and all previous samples and exact human benchmarks are preserved.

A median duration table, fitted on 139 training performances and selected by training-only cross-validation, reduces mean 32-event validation reconstruction error from 0.3544 to 0.3053 seconds. Long-note and rest errors improve on average, but individual examples can worsen: the selected Bayati reference becomes less accurate. This is an opt-in playback decoder, not a repair for lost source information or a claim of better music. New files are in ignored `models/playback_duration_v1/`.

The 18-file LSTM MIDI audit found no overlapping intervals, active-note retriggers, zero-length notes or unmatched events. Sampler release creates acoustic overlap despite valid MIDI; 30/150/1500 ms continuation-only comparisons isolate that effect. In two selected examples, LSTM boundary jumps are only 2/3 semitones and pitch four-gram repetition is zero, so those particular metrics do not explain perceived incoherence.

All 106 frozen validation tasks were used for temperature 0.8, top-p 0.9, and a mild register/repetition guard, at 16/32 events and two seeds. Lower temperature/top-p reduce leaps but increase repetitions and density; mild-guard improvements are uncertain. No alternative is promoted as more coherent. The guides under ignored `models/playback_generation_v1/` contain all fixed representative comparisons and controls. No repetitions were removed after generation. Final-test evaluation, BLEU, GUI work and new training remain on hold.

## Current Limitations and Next Steps

- Investigate the unresolved causes of irregular sequences before extending beyond the current Rast/Bayati oud selection; preserve original pair alignment.
- Define maqam-specific tuning and pitch mappings, including microtonal intervals where needed.
- Design a MIDI representation: scale degrees and duration categories alone do not specify absolute pitches or timing in beats.
- Review the Notebook 06 LSTM validation comparison, curves and paired samples; keep frozen test performances and tasks for final evaluation.
- Implement BLEU and statistical musical evaluation; account for low single-reference agreement (about 2% exact token match for the n-gram).
- Resolve the Taqāsīm tonic conflicts and half-flat tuning assumptions with expert review, and write the per-maqam playback tuning table.
- Define and conduct evaluation of continuation quality and maqam adherence.

The n-gram baseline and shared LSTM are implemented locally. BLEU evaluation, tuned quarter-tone playback, and the application interface remain unfinished.
