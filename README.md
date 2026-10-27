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

Dataset exploration is completed in [Notebook 01](notebooks/01_data_exploration.ipynb), covering archive inspection, symbolic representation, structural validation, and maqam distribution. Dataset cleaning and model development remain next steps.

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
| `notebooks/` | Research notebooks, including dataset exploration in Notebook 01. |
| `src/` | Reserved for preprocessing, representations, and model code. |
| `data/` | Local datasets; downloaded archives and extracted files are stored in `data/raw/`. Raw and processed data are ignored by Git. |
| `models/` | Reserved for trained models and checkpoints. |
| `app/` | Reserved for the planned user interface. |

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

## Current Limitations and Next Steps

- Investigate the 198 irregular sequences and 17 empty vocal slots, then define cleaning rules that preserve pair alignment.
- Define maqam-specific tuning and pitch mappings, including microtonal intervals where needed.
- Design a MIDI representation: scale degrees and duration categories alone do not specify absolute pitches or timing in beats.
- Prepare data splits and train the n-gram baseline and LSTM model.
- Define and conduct evaluation of continuation quality and maqam adherence.

Model training, MIDI conversion, and the application interface have not yet been implemented.
