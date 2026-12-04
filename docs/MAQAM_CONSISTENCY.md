# How MAQAM AI keeps continuations in the selected maqam

*Written 2026-12-04 from the current code (`main`, final studio configuration of 2026-12-02) and the existing evaluation evidence.
No model, setting or result was changed to write it.*

"Maqam consistency" covers several different things. MAQAM AI handles each one differently, so they are listed separately below.

| Concept | What MAQAM AI does | Evidence |
|---|---|---|
| **1. Identifying the input's maqam automatically** | **Not done, by design.** The musician chooses Rast or Bayati. The studio suggests a tonic and warns when the notes point elsewhere, but it does not claim to detect the maqam. A candidate detector reached 74.5% accuracy and would have raised false alarms on 14–33% of correctly labelled prompts, so it was not deployed. | [RESPONSIBLE_ML.md §C](RESPONSIBLE_ML.md), `src/maqam_check_audit.py` |
| **2. Conditioning generation on the selected maqam** | **Yes.** The prompt is transposed to the training tonic (Rast on C, Bayati on D) and encoded as tonic-relative pitches. Experimental LSTM V3 receives the selected maqam as an explicit input (a learned maqam embedding, `maqam_t` in `src/v3/model.py`). The n-gram baseline uses maqam-specific statistics (`src/motion_ngram.py`). The output is transposed back to the user's tonic. | `src/v3/model.py`, `src/inference.py`, [v3_experiment.md](v3_experiment.md) |
| **3. Enforcing permitted pitches** | **Not a hard scale mask.** At each step the sampler applies only (a) the token grammar (a pitch is always followed by a duration; no silence after silence; no padding or unknown tokens) and (b) a register guard that keeps every note within ±12 semitones of the prompt's range. Notes outside the maqam's main pitch classes are *possible* but *rare*, because the model learned them as rare. This is deliberate: real Bayati performances use Hijaz and Saba colour notes outside its basic scale, and a hard mask would remove them. | `generate` in `src/v3/model.py`; register guard in `app/backend/inference_config.json` (`register_margin: 12`) |
| **4. Preserving overall maqam identity** | **Measured, and strong for the final model.** For the representative Rast task (10 seeds × 2 continuations, through the API, 2026-12-02), V3 placed a median of **100%** of notes on Rast's pitch classes (minimum 97%), with no note outside the register guard. The hybrid n-gram baseline reached a median of 97% but fell as low as 73%. In the musician survey (pooled over all six listening samples, which are not mapped to models), maqam authenticity averaged **4.92/5**, and all 12 ratings were 4 or 5. | [REVIEWER_GUIDE.md §2](REVIEWER_GUIDE.md), [user_evidence/MUSICIAN_EVALUATION_RESULTS.md](user_evidence/MUSICIAN_EVALUATION_RESULTS.md) |
| **5. Reproducing characteristic movement, ornaments and nuance** | **Partly.** V3's rhythm, articulation and tempo following are much closer to the musicians' than LSTM v1's. The remaining gap is in Bayati's *characteristic colours*: the Hijaz and Saba notes (pitch classes +1, +4, +6 and +11 from the tonic) make up 15.1% of notes in human continuations but 6.0% in V3's 64-event continuations (validation). The continuations **stay in Bayati but become plainer**; they do not leave the maqam. Half-flat intonation and ornaments are not in the source MIDI (see [LIMITATIONS.md](LIMITATIONS.md)). | [FINAL_MODEL_SELECTION_STUDY.md §4.1](FINAL_MODEL_SELECTION_STUDY.md), [v3_experiment.md](v3_experiment.md) |

## Summary

The final model stays in the selected maqam through **conditioning and learning, not a hard constraint**. The measurements above show
it doing so reliably. This is not a mathematical guarantee: a note outside the scale remains possible, and the musician keeps the final
decision. The maqam label is the musician's choice and is not verified automatically.

## Historical note

Earlier documents report that "Bayati colour fades" in every model (LSTM v1, v2, both V3 checkpoints and the n-grams). This refers to
item 5: fewer characteristic Hijaz/Saba notes in long continuations. It does not mean that the output leaves Bayati. Four mitigations
were tested and none met its pre-set criterion: scheduled sampling, modulation oversampling, reranking and model combination
([v3_scheduled_sampling.md](v3_scheduled_sampling.md), [FINAL_MODEL_SELECTION_STUDY.md](FINAL_MODEL_SELECTION_STUDY.md)). They are kept
as negative results.
