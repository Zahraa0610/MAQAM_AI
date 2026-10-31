# MAQAM AI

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

Dataset exploration is completed in [Notebook 01](notebooks/01_data_exploration.ipynb). [Notebook 02](notebooks/02_data_preprocessing.ipynb) completes preprocessing for the initial Rast/Bayati oud prototype: audited cleaning, exact deduplication, relative event tokenization, reproducible phrase-level splits, and next-event examples. Model development remains a next step.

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
| `src/` | Reusable preprocessing in `preprocessing.py`; future model code. |
| `data/` | Local datasets; downloaded archives and extracted files are stored in `data/raw/`. Raw and processed data are ignored by Git. |
| `models/` | Reserved for trained models and checkpoints. |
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

The pipeline reads local extracted files and writes `data/processed/maqam_v1/` (ignored by Git). Exports include source slots, cleaned phrases, split-specific phrases and examples, vocabulary, an exclusion/duplicate audit, summary, raw hashes, and artifact hashes. All raw files remain unchanged. The two irregular Rast oud phrases are excluded from the prototype; 196 irregular Nahawand sequences remain outside scope, and all 17 empty vocal slots remain indexed.

Splits use seed 42, group complete normalized phrases across maqam labels, and balance approximate 80/10/10 per-maqam targets before creating windows. Contexts contain 1–16 relative events; four one-event phrases yield no examples. Vocabulary IDs enumerate the fixed 56 degree–duration combinations, with 0 reserved for padding; no preprocessing parameters are learned from held-out data. `configs/maqam_v1/test_freeze.json` preserves the original 198 test phrase IDs, maqam labels, and normalized-content SHA-256 hashes. Every pipeline run (including `export=False`) requires this tracked manifest and rejects changes to the seed, test membership, labels, or content before writing artifacts; the 1,584/198/198 phrase counts are also enforced. Missing or unreadable manifests fail closed, including on a fresh checkout with no processed outputs. The pipeline never creates or updates the tracked manifest; intentional dataset revisions require a separately reviewed version. The ignored output `test_freeze.json` remains an export copy and an additional rerun check. Archive the ignored version directory when sharing an experiment; reserve test evaluation for final model assessment. Exact matching does not detect near duplicates or establish performer/recording independence.

For Google Colab, clone/upload the repository, install `requirements.txt`, change to the checkout root, and run Notebooks 01 then 02. Persist the checkout or copy exported artifacts before the temporary runtime is discarded. `nbclient` supports automated notebook execution; interactive VS Code execution uses `ipykernel`.

## Current Limitations and Next Steps

- Investigate the unresolved causes of irregular sequences before extending beyond the current Rast/Bayati oud selection; preserve original pair alignment.
- Define maqam-specific tuning and pitch mappings, including microtonal intervals where needed.
- Design a MIDI representation: scale degrees and duration categories alone do not specify absolute pitches or timing in beats.
- Train the n-gram baseline and LSTM using the exported training data and validation split; keep the frozen test set for final evaluation.
- Define and conduct evaluation of continuation quality and maqam adherence.

Model training, MIDI conversion, and the application interface have not yet been implemented.
