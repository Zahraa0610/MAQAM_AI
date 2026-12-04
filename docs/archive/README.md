# Archived reports

These documents were written during earlier phases and are kept unchanged as the historical
record: each describes the project **as it was on its date**, so some statements are
out of date (for example "v3 is not trained" or "only 12-TET playback").
The current, authoritative status is [../MAQAM_AI_MASTER_REPORT.md](../MAQAM_AI_MASTER_REPORT.md).

Only link paths were updated when the files moved here (2026-11-24).

| File | Date | What it records | Superseded by (master report section) |
|---|---|---|---|
| [README_notebooks_01-06.md](README_notebooks_01-06.md) | to 2026-11-22 | The previous `README.md`: AMICOR exploration and preprocessing (Notebooks 01–02), Taqāsīm exploration and preprocessing (03–04), n-gram (05), LSTM v1 (06), playback diagnostics, with all numbers per notebook | C, D |
| [phase2_report.md](phase2_report.md) | 2026-11-22 | Generation study, duration decoders, LSTM v2, inference API and studio, first listening package, pace matching | C, D, E |
| [playback_followup.md](playback_followup.md) | 2026-11 | Duration calibration, MIDI/release audits, controlled sampling alternatives | E |
| [maqam_tuning_and_representation.md](maqam_tuning_and_representation.md) | 2026-11-22 | How Rast/Bayati, tonics, half-flats and durations are represented in `taqasim_v1` | B, E |
| [OVERNIGHT_HANDOVER.md](OVERNIGHT_HANDOVER.md) | 2026-11-22 | v3 implementation and Colab packaging, before training | C, G |
| [OVERNIGHT_PROGRESS_2.md](OVERNIGHT_PROGRESS_2.md) | 2026-11-23 | Shareable round-1 listening ZIP; round-2 experiments prepared | C, D |
| [v3_ablation_report.md](v3_ablation_report.md) | 2026-11-23 | Round-1 v3 results: `v3_main`, `v3_no_tempo`, `v3_no_stretch` vs v1/v2 | C |
| [v3_bayati_investigation.md](v3_bayati_investigation.md) | 2026-11-23 | Why "ends on tonic" was a window artefact; modulation notes fading in free generation | E |
| [PHASE4_PROGRESS.md](PHASE4_PROGRESS.md) | 2026-11-23 | Round-2 training, results and the **pre-registered round-2 checks** (section 3), cited by `src/v3/round2_checks.py` | C, F |
| [PRESENTATION_GUIDE.md](PRESENTATION_GUIDE.md) | 2026-12-02 | Preparation guide for the 4 December presentation: storyline, likely questions, demo plan | ../presentation/ (delivered slides) |
| [MAQAM_AI_PROJECT_STATUS.tex](MAQAM_AI_PROJECT_STATUS.tex) | 2026-11-23 | LaTeX status report (never compiled locally); figures in `../figures/` | whole report |

The pre-registered v3 evaluation rules are still active and stay in
[../v3_experiment.md](../v3_experiment.md).
