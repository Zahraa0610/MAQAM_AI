# Project contributions

**Aya Al Daouk and Zahraa Jouny contributed equally to MAQAM AI (50/50 overall).** Both are equal contributors, and both share
responsibility for understanding, defending and delivering the complete project.

| Member | AUB ID |
|---|---|
| Aya Al Daouk | 202500687 |
| Zahraa Jouny | 202500686 |

## Shared responsibilities

The team carried out the following work together and holds joint responsibility for all of it:

- **Problem definition and project planning:** the proposal, the intended users and the success condition.
- **Dataset investigation and preprocessing:**
  - the move from AMICOR to the Taqāsīm dataset;
  - tokenization and grouped performance-level splits;
  - the leakage audit.
- **Statistical and neural model development:**
  - the Kneser–Ney n-gram baseline;
  - LSTM v1, the LSTM v2 longer-training study and the Experimental LSTM v3 representation.
- **N-gram representation experiments:** order selection and the direction, interval and pitch × interval models.
- **Training, evaluation and selection:**
  - the frozen test protocol and its single run;
  - the v3 validation study and the final model selection.
- **Failure analysis and ablations:**
  - Bayati colour fading;
  - scheduled sampling, modulation oversampling, reranking and model combination;
  - v3 ablations.
- **Microtonal tuning and expressive vibrato:**
  - the tuning layer;
  - the audio microtonality experiment;
  - the pitch-bend study.
- **Application development and integration:**
  - the FastAPI backend and the React studio;
  - the reliability tests and the hosted deployment.
- **Musician evaluation and expert consultation:** the musician survey, Prof. Bakarji's review and the contact with the dataset author.
- **Responsible ML and reproducibility:**
  - the memorization and maqam-label audits;
  - the artifact manifest and the reviewer guide.
- **Documentation and delivery:** research documentation, the presentation and preparation of the demonstration.

## Confirmed records

These records come from documents and the repository. They do not imply that the work was divided by person.

- **Proposal:** both members co-authored it ([project_materials/MAQAM_AI_Proposal.pdf](project_materials/MAQAM_AI_Proposal.pdf); poster: [project_materials/MAQAM_AI_Poster.pdf](project_materials/MAQAM_AI_Poster.pdf)).
- **Frozen test manifest:** both members approved it on 1 December 2026
  (`configs/final_evaluation/manifest_v1.json`, field `approved_by`).
- **Dataset author's email:** it was addressed to Zahraa Jouny (28 October 2026), and it is the team's record of permission
  ([EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md)).
- **Git history:** this records who committed changes, not how the work was shared. Work done outside git does not appear in it,
  including Colab training, the survey, the consultations and the presentation. Commits made with an AI coding assistant carry a
  `Co-Authored-By` trailer.
