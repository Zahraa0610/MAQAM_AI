# v3 fine-tuning with scheduled sampling: diagnosis, design, limitations and launch plan

*Status 2026-11-26: all four runs trained locally on CPU (about 14 minutes in total) and evaluated on
validation only. **Result: not supported by the pre-registered checks** (§11). The website and its default model
are unchanged; no checkpoint was overwritten; the test set was not read.*

## 1. Summary

- **Problem:** v3 keeps the Bayati colour notes when it is fed real music, but loses them when it is fed its own
  output. This pattern is called *exposure bias*.
- **Experiment:** fine-tune the existing `v3_stretch_moderate_s42` twice, under identical conditions:
  - **B, control:** ordinary teacher-forced fine-tuning;
  - **C, scheduled sampling:** from epoch 2, 5–20% of pitch inputs are the model's own samples
    (Bengio et al., 2015).
  - **A:** the original checkpoint is kept unchanged as the third baseline.
- **Cost:** 500 steps per run. Each run takes about 2–4 minutes of compute on a laptop CPU, a few minutes on a
  T4.
- **Decision:** success criteria are fixed in code (`src/v3/finetune_evaluate.py`, `PRE_REGISTERED`) before any
  result. Blind A/B/C listening decides musical quality.
- **Unchanged:** the website and its default model.

## 2. Diagnosis (validation only, before any training)

**Is the drift real for the starting checkpoint?** `python -m src.v3.finetune_evaluate --models original=… --out
models/v3/finetune_baseline`:
- conditions: 106 tasks, seeds 42–44, prompts at 1×, T = 1.0, 64 events;
- characteristic classes: Bayati +1, +4, +6, +11, the training classes under 2.5% (Hijaz/Saba colours).

| Bayati colour notes, by continuation event | 1–8 | 9–16 | 17–24 | 25–32 | 33–40 | 49–56 | 57–64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Human continuation (what was played) | 12.8% | 17.8% | 13.5% | 16.0% | 13.6% | 16.3% | 18.2% |
| Model fed the **human** continuation (predicted mass) | 9.3% | 11.1% | 10.3% | 12.6% | – | – | – |
| Model fed **its own** output (what it plays) | 8.6% | 7.3% | 6.0% | 6.5% | 6.0% | 3.4% | 3.2% |

The prompts themselves contain 8.9% colour notes.

**Reading:**
- On the true context, the model's expectation of colour notes *rises* with the human continuation (9 → 13%).
- On its own context, the share falls steadily, to a quarter of the human level by events 57–64.
- The knowledge is present but not sustained once the context is its own: the signature of exposure bias that
  scheduled sampling targets.

**Everything else is already close to human at T = 1** (64 events):

| Measure | Model | Human |
|---|---:|---:|
| Pitch 4-gram repetition | 19% | 19% |
| Leaps ≥ 12 semitones | 5% | 5% |
| Register drift in the second half (semitones) | 3.9 | 3.6 |
| Pace error at 2× (32 events) | 0.27 | – |
| Pace correlation at 2× (32 events) | 0.33 | 0.52 |

These are the things fine-tuning must not break.

**Temperature trades one failure for another; it is not a fix:**
- **T = 0.7:** colour still fades (to 4.9% at 57–64), and the model loops. Its longest loop is 6.1
  repetitions against 3.5 for humans; 4-gram repetition is 38% against 19%.
- **T = 1.3:** less fading, but Rast acquires foreign notes (4.0% against 1.5% for humans).
- This matches the team's observation that higher temperature hurts coherence.

**Why the earlier fixes did not work, and why this one is different:**
- **Modulation oversampling** (`v3_modulation`) changes *what* the model sees, still with teacher forcing. It
  made prediction worse and did not keep the colours.
- **Chunked reranking** (reported failed for v1; its code and results are not in this repository) acts at
  search time, on samples whose context has already drifted.
- **Scheduled sampling** changes the *training contexts* themselves to look like generation contexts. That is
  the one mechanism the diagnosis points to.

**Is the evidence sufficient?** It justifies a small, controlled experiment, not a claim:
- The training set is small (~170k tokens), and the base run over-fitted after its 10th epoch. Any extra
  training may hurt, hence the matched control.
- Round 2 showed that seed-to-seed differences in generation statistics can exceed effect sizes, hence the
  optional seed-43 pair and bootstrap intervals over performances.

## 3. How scheduled sampling interacts with the v3 representation

| Representation part | What happens in this implementation | Why |
|---|---|---|
| Pitch `P:<offset>` | **Substituted.** With probability p, an eligible pitch input is replaced by a pitch sampled from the model's own distribution given the already-mixed history (T = 1, never `P:UNK`). | Pitch is where the drift is (§2). |
| Duration `D:<bin><l/s>` (incl. articulation) | Never substituted. The loss on the duration that directly follows a substituted pitch is **masked**. | That target is how long the musician held a *different* note; training on it would teach that duration ignores pitch. |
| Rest `R:`, phrase break `B:` | Never substituted; never inserted or removed. | Substituting across kinds would make the ground-truth targets ungrammatical (e.g. a rest followed by a duration token). Kind-preserving substitution keeps the event structure identical, so every target stays valid under the P→D grammar. |
| Tempo condition (causal local IOI bucket) | Unchanged: computed from ground-truth durations of **earlier** events only. | Durations are never substituted, so the tempo input is exactly what teacher forcing sees and contains no future information. At generation (`lock` mode) tempo is also a fixed condition, independent of sampled durations. |
| Maqam condition | Unchanged. | — |
| First 32 events of each training window | Always ground truth. | Mirrors the 32-event human prompt at generation; the LSTM state is "warmed up" on real music before it sees its own samples. |

**Causality:**
- The token substituted at position *i* is sampled from the logits at position *i − 1*, which depend only on
  inputs 0…*i − 1*.
- `tests/test_v3_finetune.py::test_no_future_information` changes every input after position *j* and checks that
  all logits before *j* are unchanged.

## 4. Implementation (`src/v3/finetune.py`)

| Choice | Value | Note |
|---|---|---|
| Start | `models/v3/v3_stretch_moderate_s42/best.pt`, SHA-256 pinned in every config | Never written. Each run uses a new folder, and the code refuses the base folder or any folder holding a `best.pt`. |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01, clip 1.0 | As proposed. |
| LR schedule | 50-step linear warm-up, cosine to 1e-5 | Added: `best.pt` holds no optimizer state, so Adam's moment estimates start from zero; a warm-up avoids a first-step jolt. |
| Budget | 5 epochs × 100 steps × 32 windows × 256 tokens | One "epoch" = 100 steps as in the original v3 run (≈ 5 passes over the data). |
| Substitution schedule | 0 / 5 / 10 / 15 / 20% by epoch | As proposed, kept: epoch 1 at 0% doubles as the optimizer warm-up. The cap is low on purpose; see §5. |
| Scheduled-sampling algorithm | **Sequential** (true Bengio) | The window is unrolled token by token, so a sample conditions on earlier samples, as in generation. The parallel two-pass approximation only exposes one-step errors. On this model it costs only about 1.3–1.7× a teacher-forced step. |
| Data stream | Identical in both arms | Same numpy seed for windows, stretch and balance. Scheduled sampling draws from a separate torch generator. Data settings are inherited from the base checkpoint. With p = 0 the scheduled-sampling code runs the teacher-forcing path exactly, so the two arms' epoch-1 weights are **bitwise identical** (tested on CPU). |
| Checkpoint selection | None: `final.pt` = weights after 500 steps | Selecting by validation loss would select for the wrong thing. Per-epoch weights `epoch_<k>.pt` are kept for inspection. |
| Monitoring | Teacher-forced validation each epoch, plus a free-running probe (106 prompts, T = 1, 32 events) | The probe is never used for selection. |
| Resume | `last.pt` every 50 steps and at each epoch, written atomically | Includes the scheduled-sampling generator state and the epoch tallies. A resumed run reproduces the uninterrupted weights exactly (tested). |

**Runs** (`configs/taqasim_v3/finetune/`):
- `v3_finetune_teacher_forcing` and `v3_finetune_scheduled_sampling`, seed 42;
- the same pair with seed 43 (recommended; cheap);
- `v3_finetune_smoke`.

A test and the notebook both check that the members of a pair differ only in name, mode and schedule, and the
seed pairs only in name and seed.

## 5. Known limitations

1. **Scheduled sampling is not a consistent objective.** Huszár (2015) shows that its optimum is not the data
   distribution in general. At ≤ 20% substitution it acts as a regularizer toward robustness. It cannot be
   expected to fully close a gap that is 75% wide by event 60.
2. **Target inconsistency remains.** After the model's own deviation, the target is still what the musician
   played next, which may imply an odd interval from the substituted note.
   - Kind preservation, duration-loss masking and sampling from the model itself (samples are usually
     plausible neighbours) limit this.
   - Leaps, register and repetition are monitored as non-regression checks.
3. **Only pitch drift is targeted.** Rhythm and phrase-structure errors (when to rest or break) are not exposed
   to the model. Tempo following is checked as a non-regression instead.
4. **Contexts are only partly model-generated.** At 20%, roughly one pitch input in five, and in practice about
   half of those differ from the musician's note, so the input is changed at about 1 in 10 eligible pitches.
   Generation uses 100% model output. If C helps but too little, the next step is a higher cap (e.g. 40%) with
   the same control, not a different method.
5. **Small data:** extra epochs risk over-fitting. The control (B) measures exactly this; validation loss is
   reported but not used to decide.
6. **No sampling-time register guard in training.** Training samples are not limited to ±12 semitones,
   because a training-time range would have to look at future notes. Out-of-range samples are rare at T = 1.
7. **Tight pace limit:** the original model's pace error at 2× is 0.271 under the new three-seed protocol,
   against the inherited limit of 0.278. A treatment could fail that check through noise. The limit was kept
   unchanged on purpose rather than loosened after seeing baseline data.

## 6. Evaluation and pre-registered success criteria

`python -m src.v3.finetune_evaluate` compares A, B, C and the seed-43 pair if present.

**Setup:**
- the 106 frozen validation tasks;
- 64-event continuations, analysed at 16, 32 and 64 events;
- prompts at 1× with T = 0.7, 1.0 and 1.3, and at 2× slower with T = 1.0;
- seeds 42–44, ±12 register guard, tempo lock;
- the **same random stream for every model** (common random numbers).

**Reported:**
- teacher-forced bits/event and pitch bits/note, overall, per maqam and per group;
- the exposure-bias table of §2 for every model;
- colour share by 8-event position;
- pitch-class distance to the training profile and to the prompt;
- 4-gram repetition and longest loop, steps, leaps (≥ 7 and ≥ 12), boundary interval, outside-register share,
  early and late register drift;
- rests and breaks, notes/s, pace error and pace correlation;
- timing integrity;
- paired differences with 95% bootstrap intervals over the 20 validation **performances** (the independent
  unit).

**Pre-registered checks** (in code, dated 2026-11-26, before any fine-tuned model):
- **Primary:** Bayati colour share in events 33–64 (1×, T = 1.0).
  - C − B > 0 with the 95% interval above 0.
  - The seed-43 pair has the same sign, if trained.
- **Non-regression,** C against B:
  - pitch bits/note no more than 0.02 worse, overall and for Bayati;
  - repetition, longest loop, leaps ≥ 12, outside-register share, late register drift and pitch-class distance
    to the training profile each no more than 1.5× further from human than B (with a small absolute slack),
    for each maqam;
  - pace error at 2× ≤ 0.278;
  - pace correlation at 2× ≥ B − 0.05;
  - 0 overlaps and 0 non-positive notes.
- **Decision:**
  - all pass → C goes to blind listening against A and B;
  - otherwise → reported as not supported.
  - Neither outcome changes the website.

**Descriptive only:**
- T = 0.7 and 1.3, the 16/32-event views, and B − A, which shows what extra training alone does.
- With 10 Bayati validation performances, intervals will be wide; "no detectable effect" is a likely and
  acceptable outcome.

## 7. Listening examples (for the discussion with Professor Bakarji)

`python -m src.v3.finetune_listening --tuning both --share dist/MAQAM_AI_finetune_listening.zip`

**What it produces:**
- 8 validation excerpts (the same tasks as listening rounds 1–2: 2 per maqam × dataset group), each continued
  for 32 and for 64 events: 16 items × A/B/C.
- **Identical conditions** for every version: the same exact human prompt, then a 1 s pause; length; T = 1.0;
  ±12 guard; tempo lock; instrument; tuning (12-tone, plus a provisional maqam-tuned copy); and random stream.
- **Shuffled letters** per item, with a private answer key (`models/v3/finetune_listening/package/`).
- **The shareable ZIP** omits the key and MIDI, uses neutral names and fixed timestamps, and checks that the WAVs
  carry no metadata.

**Instrument:** the CC0 guitar when its sample bank is installed, otherwise the project's synthetic plucked
string (not an oud). The key records which was used.

## 8. Step-by-step launch

**Option 1: on your laptop (CPU, about 15 minutes for all four runs).** Measured here at 0.21 s per
teacher-forcing step and 0.36 s per scheduled-sampling step.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_v3_finetune        # 17 tests, ~10 s
.\.venv\Scripts\python.exe -m src.v3.finetune --config configs/taqasim_v3/finetune/v3_finetune_teacher_forcing.json
.\.venv\Scripts\python.exe -m src.v3.finetune --config configs/taqasim_v3/finetune/v3_finetune_scheduled_sampling.json
.\.venv\Scripts\python.exe -m src.v3.finetune --config configs/taqasim_v3/finetune/v3_finetune_teacher_forcing_s43.json
.\.venv\Scripts\python.exe -m src.v3.finetune --config configs/taqasim_v3/finetune/v3_finetune_scheduled_sampling_s43.json
```

- Each command writes `models/v3/<run>/`.
- Re-running a command resumes an interrupted run, or returns at once if the run is finished.

**Option 2: Google Colab (Notebook 08).**
1. `python -m src.v3.package_finetune` → `dist/maqam_v3_finetune_bundle.zip` (4.6 MB, private: data package plus
   base checkpoint, no test data).
2. Upload it to `MyDrive/MAQAM_AI_v3/`, open `notebooks/08_colab_scheduled_sampling.ipynb`, and choose a T4.
3. Run Steps 1–8 in order.
   - Step 5 is the smoke test and prints the measured time per step.
   - After a disconnect, run Steps 1–4 again, then Step 6.
4. Download `MyDrive/MAQAM_AI_v3/export/maqam_v3_finetune_runs.zip` into `dist/`, then run
   `python -m src.v3.import_runs dist/maqam_v3_finetune_runs.zip --configs configs/taqasim_v3/finetune`.

**Then, either way:**

```powershell
.\.venv\Scripts\python.exe -m src.v3.finetune_evaluate          # ~10 min CPU -> models/v3/finetune_comparison/COMPARISON.md (+ figure)
.\.venv\Scripts\python.exe -m src.v3.finetune_listening --tuning both --share dist/MAQAM_AI_finetune_listening.zip
```

## 9. If scheduled sampling does not help

Report it as a negative result and keep the original v3. In order of cost:

1. **Same experiment, higher cap** (e.g. 0 → 40%) **or longer** (10 epochs), with the same control. Cheap. Only
   if C moved in the right direction but too little.
2. **An explicit, persistent modulation state.** The diagnosis says the model forgets that it is in a Hijaz or
   Saba passage once its own notes stop reinforcing it.
   - Give it a slowly varying conditioning input: the jins of the recent phrase, estimated causally from the
     prompt and its own notes.
   - This addresses memory, not exposure, and fits the existing conditioning embeddings.
   - It needs care so it does not become an imposed musical rule.
3. **Professor forcing** (Lamb et al., 2016): match hidden-state statistics between teacher-forced and
   free-running passes with a discriminator. It is more principled than scheduled sampling, but adversarial
   training on 170k tokens is fragile; not before the deadline.

## 10. Files

| File | Purpose |
|---|---|
| `src/v3/finetune.py` | Fine-tuning (both modes), scheduled-sampling core, probe, resume, export |
| `src/v3/drift.py` | One shared definition of every drift measure (used on Colab and locally) |
| `src/v3/finetune_evaluate.py` | Comparison, exposure-bias table, bootstrap, pre-registered checks, figure |
| `src/v3/finetune_listening.py` | Blind A/B/C stimuli and shareable ZIP |
| `src/v3/package_finetune.py` | Colab bundle |
| `src/v3/import_runs.py` | Now also imports fixed-budget runs (`final.pt`, `--configs`) |
| `configs/taqasim_v3/finetune/*.json` | The five configs |
| `notebooks/08_colab_scheduled_sampling.ipynb` | Colab training (Notebook 07 is unchanged) |
| `tests/test_v3_finetune.py` | 17 regression tests |
| `src/v3/finetune_figures.py` | Summary table and the three figures for the professor |

**Reproduction note:**
- **Problem:** `src/v3/build.py` writes JSON with the platform's line endings and `str(Path)`, so a build on
  macOS/Linux gives different *bytes* (not content) for `v3_vocabulary.json` and `v3_validation_tasks.json`
  than the Windows build the checkpoints were trained with. `team_transfer verify` then reports a vocabulary
  mismatch.
- **Workaround used here:** unpack the team ZIP; it supplies the vocabulary and manifest. Then rewrite
  `v3_validation_tasks.json` with CRLF and a backslash source path; its tasks are identical, and the result was
  checked against the manifest hash.
- **Permanent fix:** write these files with `newline='\n'` and a POSIX path. That would change the vocabulary
  fingerprint, so it should be done together with re-pinning, not now.

## 11. Results (2026-11-26, validation only)

**Integrity checks before training** (`models/v3/finetune_runs_log/pre_training_checks.json`):
- **Vocabulary:** the Windows/Mac files differ only by a carriage return before every line feed. Token IDs, ID
  order, size (87), statistics and the rebuilt training/validation data are identical.
- **Base checkpoint:** SHA-256 `cdad1e3e…` before and after, identical to the Drive download, and set read-only.
- **Criteria:** the pre-registered block is byte-identical to the 2026-11-26 version (fingerprint checked after
  the evaluation).

**Training:** all four runs were stable, with no loss spikes. At p = 20% the model's own sample differed from
the musician's note in 9.5% of eligible pitch inputs.

### 11.1 Summary table

Prompts at 1×, T = 1.0, 64 events, 106 prompts × 3 seeds. Pace columns: 2× slower prompts, 32 events.

| System | pitch bits/note (Bayati) | Bayati colour, events 33–64 | 4-gram repetition | longest loop | leaps ≥ 12 | outside prompt register | register drift, 2nd half | pace error 2× | pace corr. 2× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Human | – | 15.1% | 17.5% | 3.37 | 3.6% | 25.0% | 4.05 | 0 | 0.52 |
| A original v3 | 1.766 (1.859) | 4.3% | 19.0% | 3.59 | 4.0% | 23.7% | 4.15 | 0.271 | 0.33 |
| B teacher forcing s42 | 1.765 (1.852) | 3.6% | 18.2% | 3.37 | 3.1% | 26.3% | 4.43 | 0.268 | 0.33 |
| C scheduled sampling s42 | **1.742 (1.829)** | 4.3% | 18.1% | 3.57 | 3.5% | 26.3% | 4.46 | 0.243 | 0.32 |
| B teacher forcing s43 | 1.764 (1.853) | 3.5% | 18.3% | 3.45 | 3.5% | 23.2% | 3.85 | 0.266 | 0.30 |
| C scheduled sampling s43 | **1.743 (1.832)** | 5.1% | 15.9% | 3.42 | 3.4% | 25.7% | 4.39 | 0.253 | 0.28 |

Figures: `models/v3/finetune_comparison/fig1_bayati_colour_by_position.png`, `fig2_effect_intervals.png`,
`fig3_temperature.png`. Full tables are in `COMPARISON.md` (private folder).

### 11.2 Pre-registered checks

**Primary: FAIL.** Bayati colour share in events 33–64, C − B:

| Seed | Difference | 95% interval | Significant |
|---|---:|---|---|
| 42 | +0.7 pp | [−1.2, +2.3] | No |
| 43 | +1.6 pp | [+0.6, +2.5] | Yes |

The direction is the same in both seeds, but only seed 43 is significant.

**Non-regression: 16 of 17 pass.**
- **The failure is Rast notes outside the prompt's register (seed 42):** 28.3% against 27.1% for the control and
  27.0% for humans.
  - That is small in absolute terms. It fails because the control happens to sit almost exactly on the human
    value, and C exceeds the 1.5× factor and the 1-point slack.
  - The seed-43 pair points the same way and is significant there: Rast outside register +6.0 pp
    [+1.3, +10.4], late register drift +0.9 semitones.
- **Rast in general:** scheduled sampling makes Rast wander slightly more. Seed 42 also shows longer loops
  (+0.36 repeats, significant) and more foreign notes (2.3% vs 1.5% for the control and for humans).
- **Everything else passes:** prediction, repetition, Bayati register, leaps, pace and timing integrity.

**Verdict:** scheduled sampling is not supported. Following the rule, C would not go forward as a listening
candidate. The A/B/C examples were built anyway, for the discussion, and are labelled as such.

### 11.3 Does scheduled sampling reduce drift, or is it extra training?

**Neither reduces drift.**
- **The fade has the same shape in every model** (figure 1). At T = 1, every free-running model plays about
  8% colour notes in events 1–8 and 2.4–5.9% by events 57–64, against 13–18% for humans.
- **The gap is not closed:**
  - the exposure-bias table still shows a large difference between what the model expects on the human
    continuation (about 12% by events 25–32) and what it plays (4–7%);
  - the teacher-forced expectation itself barely moved (12.0–12.1% vs 12.6% for the original).

**Extra training alone made colour retention slightly worse:**
- B − A = −0.7 pp in events 33–64 (seed 42: [−1.7, +0.2]). Both control seeds fall from 4.3% to 3.5–3.6%.
- It also slightly reduced loops and leaps.

**Scheduled sampling cancels that loss but does not beat the original:**
- C − A = −0.0 pp [−1.9, +1.6] for seed 42. Seed 43 sits at 5.1% against 4.3% for the original (+0.8 pp; there is no paired interval for this comparison).
- So the C − B advantage is mostly B getting worse, not C getting better.

**What scheduled sampling did change is prediction:**
- Teacher-forced pitch bits/note improved by 0.022–0.023 in both seeds (1.742/1.743 vs 1.764/1.765), and
  Bayati and Johnny improved most.
- This is the clearest, most reproducible effect of the experiment. It acted as a regulariser.
- It is a second case in this project (after LSTM v2) where **lower validation loss did not produce better
  free-running statistics.**

**Temperature robustness:** no consistent gain (figure 3).
- **T = 0.7:** C keeps more colour than B in both seeds (6.0/5.5% vs 1.8/4.4%) and loops less than the original
  (4.7/4.5 vs 5.1 repeats), but the control loops least (4.3/4.4).
- **T = 1.3:** C seed 42 shows a large colour rise (10.8%) that seed 43 does not reproduce (6.0%). Rast foreign
  notes rise most for C (4.5–4.7% vs 3.1–3.2% for B, human 1.5%).
- These are descriptive; no interval was pre-registered for them.

**Uncertainty:**
- **Small unit of evidence:** 10 Bayati and 10 Rast validation performances.
- **Large seed noise:** the two scheduled-sampling seeds differ by 0.8 pp in the primary metric, larger than
  the seed-42 effect itself.
- **Weak dose:** at most about 10% of pitch inputs were actually changed.
- **Limits of the conclusion:** the result rules out a large effect from *this* dose of scheduled sampling. It
  does not rule out a small one, or an effect at a higher substitution rate.

### 11.4 Listening examples

`dist/MAQAM_AI_finetune_listening.zip` (blind):
- 16 items (8 excerpts × 32 and 64 events) × A/B/C, in 12-tone and provisional maqam tuning;
- synthetic plucked string; B and C are the seed-42 runs.

The private key and per-item statistics (loops, register wandering, items with no colour in the second half)
are in `models/v3/finetune_listening/package/`.
- Across the 16 items, every system has items with no Bayati colour in the second half: A 5, B 5, C 4.
- C has the most "register wander" flags (7, against 5 for A and B), consistent with §11.2.

### 11.5 Recommendation

1. Keep the original `v3_stretch_moderate_s42` as the experimental v3; nothing changes on the website.
2. For the report:
   - **Positive result:** scheduled sampling is a cheap regulariser for prediction.
   - **Negative result:** at ≤ 20% it does not reduce free-running drift.
   - **Evidence:** the exposure-bias table is the clearest picture of the problem.
3. If there is time after the deadline, the explicit modulation-state idea of §9.2 targets the observed failure
   more directly than a stronger scheduled-sampling dose. The model forgets the colour regardless of how it was
   trained, which points at memory rather than exposure. A 40% dose (§9.1) is cheap, but the evidence here gives
   no reason to expect more than a small effect.
