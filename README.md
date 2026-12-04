<div align="center">

<img src="app/frontend/public/favicon.svg" width="64" alt="MAQAM AI logo">

# MAQAM AI

**An Arabic maqam co-composer: continue a melody in Rast or Bayati**

*EECE 490, American University of Beirut. Aya Al Daouk and Zahraa Jouny (equal contributors).*

[**▶ Live studio**](https://maqam-ai-d5qf.onrender.com/#/studio) ·
[**🎬 Demo video (1:36)**](docs/demonstration/MAQAM_AI_Demo.mp4) ·
[**Slides (PDF)**](docs/presentation/MAQAM_AI_Final_Presentation.pdf) ·
[Slides (PPTX, with notes)](docs/presentation/MAQAM_AI_Final_Presentation.pptx) ·
[**Reviewer guide**](#start-here--reviewer-guide) ·
[Rubric evidence map](docs/RUBRIC_EVIDENCE_MAP.md)

<img src="docs/figures/app/studio_generation.png" width="820" alt="The MAQAM AI studio on the hosted site: a Rast prompt in blue, a generated continuation in copper, playback controls and the pace-matching and maqam-tuning options">

<sub>Real screenshot from the demo video: a Rast prompt (blue) and a generated continuation (copper) in the hosted studio.</sub>

</div>

## The problem, the users and the research question

A composer or music student writing a melody in maqam **Rast** or **Bayati** often gets stuck after the first phrase. Most music-AI tools
work on the Western 12-tone grid and know nothing about maqam. **MAQAM AI** takes the unfinished melody as MIDI and proposes **1–4
continuations** in the chosen maqam. The musician can listen to them, compare them, and download them as MIDI or WAV to keep editing.
It suggests; the musician decides.

**Research question:** with a small symbolic corpus of Arabic improvisations, can a sequence model continue a maqam melody closer to how
musicians continue it than a statistical n-gram baseline, and which representation choices matter most under that data scarcity?

## Start Here — Reviewer Guide

About ten minutes, nothing to install. The full version with measured expected results is [docs/REVIEWER_GUIDE.md](docs/REVIEWER_GUIDE.md).

| # | Step | Where / what to expect |
|---|---|---|
| 1 | Understand the problem and the user | The section above; slides 1–3 of the [presentation](docs/presentation/MAQAM_AI_Final_Presentation.pdf) |
| 2 | Watch the demonstration | [MAQAM_AI_Demo.mp4](docs/demonstration/MAQAM_AI_Demo.mp4), 1 min 36 s; [timestamps](docs/demonstration/README.md) |
| 3 | Open the live application | <https://maqam-ai-d5qf.onrender.com/#/studio>. The first visit after a quiet period takes about a minute; **Studio readiness** should say **Generation available** |
| 4 | Download a representative input (team-authored; separate from the melody in the video) | [rast_example.mid](docs/examples/rast_example.mid) (24 notes, Rast on C) · [bayati_example.mid](docs/examples/bayati_example.mid) (24 notes, Bayati on D) |
| 5 | Generate with **Experimental LSTM V3** | Upload `rast_example.mid`; maqam **Rast**, tonic **C** (suggested); model **MAQAM AI — LSTM**; length **32 events**; **2 threads**; temperature **1.0**; press **Generate continuations**. **Expected:** two continuations in copper after the blue prompt, in under 1 s. Measured over 10 seeds × 2 threads: a median of 100% of notes on Rast's pitch classes (minimum 97%), and none outside ±12 semitones of the prompt |
| 6 | Listen and export | Play the prompt and continuation with the seekable player; download **MIDI** and **WAV**. Optional: experimental maqam tuning and vibrato A/B |
| 7 | Repeat with the **hybrid n-gram baseline** | Model **N-gram — Statistical baseline** (pitch × interval). **Expected:** wider range (median 13 vs 10.5 semitones), simpler rhythm, and as low as 73% in-maqam notes in some continuations |
| 8 | Try a difficult case | Upload `bayati_example.mid` but choose **Rast**. It still generates and only warns about the tonic: the maqam label is the musician's choice and is not verified ([why](docs/RESPONSIBLE_ML.md)). Invalid files are refused with an explanation ([54 reliability cases](docs/RELIABILITY_TEST_REPORT.md)) |
| 9 | Inspect the strongest results | [Key results](#key-results) below |
| 10 | Check a result independently | Run `python -m src.motion_study select --output /tmp/sel` (public data only, about 2 min): it re-derives n-gram order N = 4 at 4.6985 bits/event, exact to 4 decimals. Also `python docs/user_evidence/verify_survey.py` prints `PASS`. All commands and tolerances: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) |

## Final model selection

| Shown in the studio | Model | Evidence |
|---|---|---|
| **MAQAM AI — LSTM** (default) | **Experimental LSTM V3**, checkpoint `v3_stretch_moderate_s42`: a maqam- and tempo-conditioned 2-layer LSTM with 16 duration classes, legato/detached articulation, rests, phrase breaks and time-stretch augmentation | Validation study with decision rules fixed before the results ([FINAL_MODEL_SELECTION_STUDY.md](docs/FINAL_MODEL_SELECTION_STUDY.md)). **Not part of the frozen test**, which was run before V3 was selected |
| **N-gram — Statistical baseline** | Hybrid pitch × interval Kneser–Ney n-gram, N = 4 | Frozen test ([FINAL_EVALUATION.md](docs/FINAL_EVALUATION.md)) |
| Hidden, still served by id | LSTM v1 (tested fallback), LSTM v2, `v3_main`, pitch n-gram | Frozen test for v1, v2 and the pitch n-gram |

Configuration: [app/backend/inference_config.json](app/backend/inference_config.json). **How maqam consistency is achieved**
(conditioning and learning rather than a hard scale mask, and what is and is not guaranteed): [docs/MAQAM_CONSISTENCY.md](docs/MAQAM_CONSISTENCY.md).

## Key results

Five kinds of evidence, kept separate. All numbers are taken from the linked reports; brackets are 95% paired bootstrap confidence
intervals.

| Kind | Finding | Evidence |
|---|---|---|
| **Generation vs human statistics** (frozen test, run once) | LSTM v1 generates much closer to human continuations than the pitch n-gram: distance 0.146 vs 0.406, **difference −0.260 [−0.340, −0.161]** (100 tasks, 20 unseen performances, 3 seeds). It is also closer than the pitch × interval n-gram (−0.155 [−0.219, −0.059]) | [FINAL_EVALUATION.md §5](docs/FINAL_EVALUATION.md) |
| **Next-token prediction ≠ generation** | The pitch × interval n-gram *predicts* pitch better than LSTM v1 (1.955 vs 2.006 bits/note on test) yet *generates* further from the musicians (0.301 vs 0.146). LSTM v2 predicts better than v1 but does not generate better (+0.003 [−0.038, +0.041]) | same; [DIRECTION_NGRAM_STUDY.md](docs/DIRECTION_NGRAM_STUDY.md) |
| **Experimental V3** (validation) | Better pitch prediction (1.766 vs 1.942 bits/note for v1). Rhythm much closer to the musicians' (rhythm distance 0.884 vs 1.442; difference +0.558 [+0.435, +0.655]). Detached notes 23% (human 26%, v1 3%). Follows the user's tempo: pace error 0.25 vs 0.79 for v1 on 2×-slower prompts. Combining models gave no gain | [FINAL_MODEL_SELECTION_STUDY.md §4](docs/FINAL_MODEL_SELECTION_STUDY.md) |
| **Scarce data** (approved constraint) | The pitch × interval n-gram trained on 25% of the data matches the original n-gram trained on 100% (2.12 vs 2.14 pitch bits/note). Every learning curve is still improving at 100% | [DATA_EFFICIENCY_STUDY.md](docs/DATA_EFFICIENCY_STUDY.md) |
| **Decoding** | Temperature 1.0–1.1 keeps note-to-note jumps within human variation; lower temperatures loop | [temperature study](docs/figures/temperature_study/REPORT.md) |
| **Musician listening judgements** (n = 2) | An oud player and a qanun player with nine years of experience. Pooled over 6 anonymous samples × 2 musicians: maqam authenticity **4.92/5**, melodic coherence 4.17, continuity 4.17, rhythmic naturalness 4.00. Samples are not mapped to models, so these are not V3-specific scores | [MUSICIAN_EVALUATION_RESULTS.md](docs/user_evidence/MUSICIAN_EVALUATION_RESULTS.md) |
| **Practical usefulness** | **2/2** musicians found the continuations *usable with minor editing* (self-reported) | same; `verify_survey.py` |
| **Reliability** | 54/54 end-to-end API cases behaved as expected (ordinary, difficult, invalid, repeated, missing-model); 12/12 browser tests; at most 0.72 s per request on a laptop CPU (64 events × 4 continuations) | [RELIABILITY_TEST_REPORT.md](docs/RELIABILITY_TEST_REPORT.md) |
| **Responsible ML** | No split leakage; the models copy training material less than human continuations do; the copying audit predates V3 | [RESPONSIBLE_ML.md](docs/RESPONSIBLE_ML.md) |

**Expert consultation.** Prof. Joseph Bakarji (instructor, AI and music) reviewed the model's output on 12 November 2026. At that point
the pitch n-gram and LSTM v1 existed; V3 did not. He gave a positive assessment and named a larger dataset as the most promising
improvement ([EXPERT_FEEDBACK.md](docs/EXPERT_FEEDBACK.md)). Controlled negative results, including scheduled sampling, modulation
oversampling, reranking and model combination, are kept on purpose: [docs/RESEARCH_INDEX.md](docs/RESEARCH_INDEX.md).

## Installation and local run

Requirements: Python 3.10+ (3.12 and 3.13 used), Node 20.19+ or 22.12+, Git. CPU only.

```bash
git clone https://github.com/Zahraa0610/MAQAM_AI.git && cd MAQAM_AI
python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt scipy -r app/backend/requirements-dev.txt
# 1) public raw data (no explicit licence: download it yourself, do not redistribute)
mkdir -p data/raw/taqasim
.venv/bin/python -c "import urllib.request, src.taqasim as T; urllib.request.urlretrieve(T.ARCHIVE_URL, 'data/raw/taqasim/taqasim_midi.zip')"
.venv/bin/python -m src.taqasim_preprocessing      # rebuilds data/processed and verifies the frozen split manifests
.venv/bin/python -m src.v3.build                   # V3 data (train + validation only)
# 2) trained checkpoints: private, on request (docs/REPRODUCIBILITY.md §3), then
.venv/bin/python -m src.motion_study select        # rebuilds the direction/interval n-grams (~2 min)
.venv/bin/python -m src.pitchbend_study            # rebuilds the vibrato profile
.venv/bin/python -m src.verify_setup               # checks every artifact against docs/REVIEWER_ARTIFACT_MANIFEST.json
```
On Windows, use `.venv\Scripts\python.exe` and `New-Item -ItemType Directory -Force data/raw/taqasim`.

**Run the studio** in two terminals, from the repository root:
```bash
.venv/bin/python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
npm --prefix app/frontend ci && npm --prefix app/frontend run dev
```
Open <http://127.0.0.1:5173/#/studio>. The API docs are at <http://127.0.0.1:8000/docs>. Without checkpoints the page and upload work,
and generation is disabled with a clear message. To restore the previous configuration (LSTM v1 default, all six models visible), start
the backend with `MAQAM_INFERENCE_CONFIG=inference_config.research_all_models.json`.

**Tests**
```bash
.venv/bin/python -m unittest discover -s tests                 # research (2 AMICOR tests need optional Notebook 01 data)
.venv/bin/python -B -m unittest discover -s app/backend/tests  # API with real checkpoints
npm --prefix app/frontend test && npm --prefix app/frontend run build
npm --prefix app/frontend run test:browser                     # both servers running, Chrome installed
.venv/bin/python -m src.reliability_check                      # 54 end-to-end cases + latency
```

**Evaluation and reproduction:** the exact commands, seeds, expected outputs and tolerances, the frozen manifest, and how course
staff can obtain the private checkpoints are in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). The test split was evaluated
once and is guarded against reruns.

## Current scope and future directions

Full discussion: [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

- **Data:** useful maqam patterns were learned from a small, specialised corpus (179 performances; one performer group has 85% of the
  notes). Every learning curve is still rising, and a larger, more diverse dataset is the clearest next step, as Prof. Bakarji also noted.
- **Maqams:** Rast and Bayati on any tonic, a deliberate scope for controlled evaluation. The pipeline extends to other maqams given data.
- **Expressiveness:** pitch, duration, articulation, rests, phrase breaks and tempo are modelled, and V3 improved rhythm and tempo
  following. Ornaments, dynamics and long-range form are next. Long Bayati continuations use fewer Hijaz/Saba colour notes than
  musicians do (they stay in Bayati but become plainer).
- **Microtones:** the source MIDI stores half-flats as 12-tone keys. Optional maqam-tuning and data-derived vibrato layers restore an
  approximation. Annotated microtonal data would let the model learn intonation directly.
- **Symbolic output:** MAQAM AI produces editable MIDI ideas, not oud or qanun audio synthesis. This is a design choice.
- **Evaluation:** the musician study is preliminary (n = 2, encouraging). V3 is validation-selected; a new held-out or blinded
  listening benchmark would strengthen it. An independent rerun is still to be done.

## Team and contributions

**Aya Al Daouk and Zahraa Jouny contributed equally to MAQAM AI (50/50 overall)** and share responsibility for the research,
implementation, evaluation, application, documentation and delivery ([docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md)). Parts of the
code and documentation were written with an AI coding assistant; those commits carry a `Co-Authored-By` trailer in the git history.

## Project materials and documentation

| What | Where |
|---|---|
| Final presentation | [PDF](docs/presentation/MAQAM_AI_Final_Presentation.pdf) · [PPTX with speaker notes and appendices](docs/presentation/MAQAM_AI_Final_Presentation.pptx) |
| Demonstration | [video and timestamps](docs/demonstration/README.md) |
| Proposal and poster | [proposal](docs/project_materials/MAQAM_AI_Proposal.pdf) · [poster](docs/project_materials/MAQAM_AI_Poster.pdf) |
| Rubric evidence (13 criteria, no self-assigned scores) | [RUBRIC_EVIDENCE_MAP.md](docs/RUBRIC_EVIDENCE_MAP.md) · [EVIDENCE_INDEX.md](docs/EVIDENCE_INDEX.md) |
| All studies, including negative results | [RESEARCH_INDEX.md](docs/RESEARCH_INDEX.md) · [master report](docs/MAQAM_AI_MASTER_REPORT.md) · [status](docs/FINAL_PROJECT_STATUS.md) |
| Musician survey and expert feedback | [user_evidence/](docs/user_evidence/MUSICIAN_EVALUATION_RESULTS.md) · [EXPERT_FEEDBACK.md](docs/EXPERT_FEEDBACK.md) |
| Responsible ML · limitations · maqam consistency | [RESPONSIBLE_ML.md](docs/RESPONSIBLE_ML.md) · [LIMITATIONS.md](docs/LIMITATIONS.md) · [MAQAM_CONSISTENCY.md](docs/MAQAM_CONSISTENCY.md) |

| Path | Contents |
|---|---|
| `app/` | Website: `frontend/` (React, TypeScript, Vite) and `backend/` (FastAPI). [app/README.md](app/README.md) |
| `src/` | Data processing, models, generation, inference, studies and audits; `src/v3/` for V3 |
| `configs/` | Frozen split and task manifests, V3 configs, final-selection rules, final-evaluation manifest |
| `notebooks/` | 01–02 AMICOR, 03–04 Taqāsīm preprocessing, 05 n-gram, 06 LSTM v1, 07–09 Colab (V3, scheduled sampling, audio microtonality) |
| `tests/` | Research tests (`app/backend/tests`, `app/frontend` for the application) |
| `deploy/`, `Dockerfile`, `render.yaml` | Hosted deployment; model files are fetched privately at start-up |
| `docs/` | Reports, studies, evidence, presentation, demonstration, examples, figures, [archive](docs/archive/README.md) |
| `models/`, `data/`, `dist/` | Private and git-ignored: checkpoints, datasets, shareable ZIPs |

## Data and attribution

- **Taqāsīm MIDI dataset:** F. Al-Ghawanmeh, A. R. Jensenius and K. Smaïli,
  [*How can machine translation help generate Arab melodic improvisation?*](https://aclanthology.org/2023.eamt-1.38/), EAMT 2023
  ([repository](https://github.com/FadiGhawanmeh/TaqasimDataset)). **The dataset author, Dr. Fadi Al-Ghawanmeh, recommended it for this
  project and approved our use of it** (email to Zahraa Jouny, 28 October 2026). The repository asks for citation and has no explicit
  licence, and the approval does not cover redistribution, so the MIDI files and derived checkpoints are not published.
- **AMICOR** ([repository](https://github.com/FadiGhawanmeh/AMICOR)): the original dataset of Notebooks 01–02, kept for reproducibility.
- **Fonts:** SIL OFL 1.1, notices in `app/frontend/public/font-licenses/`. **Guitar samples** for offline listening files: FreePats, CC0.
