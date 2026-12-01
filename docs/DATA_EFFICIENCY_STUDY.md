# Data-efficiency study (approved constraint: scarce maqam-labelled data)

*Validation only; the validation and test sets never change. Code: [src/data_efficiency.py](../src/data_efficiency.py).
Outputs (private): `models/data_efficiency_v1/` (`subsets.json`, `ngram_results.json`, `lstm_results.json`, `REPORT.md`).*

## Design (fixed before results)

- **Subsets:** 25 / 50 / 75 / 100% of the 139 training performances, drawn by **leakage group** (performances sharing a passage stay
  together), stratified by maqam × dataset group, **nested** (each subset extends the smaller one). Actual sizes: 36–44, 70–76, 105–111, 139.
- **Replicates:** n-grams 5 subset draws per fraction; LSTM 2 runs per fraction (different draw and training seed). At 100% the LSTM runs
  differ only in seed.
- **Fixed settings:** n-gram orders as selected on full data (pitch 4, direction 3, interval 4); emissions and interval vocabularies refit
  on each subset. LSTM = exactly the v1 architecture and budget (16 epochs, patience 3, early stopping on validation).
- **Metrics:** common 374-event space on identical validation targets; rare notes = pitch classes with < 2% share of the maqam's training
  notes; generation proxies on the 106 validation tasks (32 events, seed 42, balanced decoding). The generation distance here uses 9
  statistics and one seed, so it is not comparable with the 14-statistic distance elsewhere.

**Reproduce:** `python -m src.data_efficiency subsets`, `ngrams`, `train-lstm --fraction F --rep R` (8 runs, ≈ 2.5 h on a laptop CPU with
4 in parallel), `lstm-score`, `report`.

## Results (mean ± SD over replicates)

![learning curves](figures/final/fig_learning_curves.png)

| Model | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| **pitch bits/note** | | | | |
| pitch n-gram | 2.652 ± 0.083 | 2.389 ± 0.052 | 2.232 ± 0.028 | 2.144 |
| direction n-gram | 2.561 ± 0.036 | 2.499 ± 0.023 | 2.455 ± 0.014 | 2.430 |
| interval n-gram | 2.209 ± 0.018 | 2.093 ± 0.012 | 2.021 ± 0.011 | 1.982 |
| pitch × interval | **2.122 ± 0.039** | **1.975 ± 0.023** | **1.885 ± 0.014** | **1.833** |
| LSTM (v1 architecture) | 2.406 ± 0.088 | 2.167 ± 0.025 | 2.043 ± 0.001 | 1.929 ± 0.003 |
| **rare-note pitch bits** | | | | |
| pitch n-gram | 5.57 ± 0.46 | 5.00 ± 0.32 | 4.52 ± 0.09 | 4.22 |
| interval n-gram | **2.82 ± 0.12** | **2.77 ± 0.11** | **2.69 ± 0.02** | **2.64** |
| pitch × interval | 3.82 ± 0.24 | 3.56 ± 0.20 | 3.30 ± 0.05 | 3.13 |
| LSTM | 4.84 ± 0.37 | 4.37 ± 0.04 | 4.25 ± 0.17 | 3.61 ± 0.03 |
| **generation distance to human (9 stats, 1 run)** | | | | |
| pitch n-gram | 0.733 | 0.782 | 0.769 | 0.679 |
| pitch × interval | 0.514 | 0.484 | 0.497 | 0.474 |
| LSTM | **0.213** | **0.220** | **0.269** | **0.185** |
| **training / fitting time** | n-grams < 1 s | | | LSTM 488 s (25%) → 1,305 s (100%) |

The retrained 100% LSTM (1.929 pitch bits/note) reproduces LSTM v1 (1.942) within seed variation.

## Findings

1. **Scarce data hurts the pitch n-gram most:** from 100% to 25% it loses 0.51 bits/note and 1.35 bits on rare notes. The LSTM loses
   0.48 bits/note; the interval models lose only 0.23–0.29.
2. **Relative (interval) information is the most data-efficient for prediction:** pitch × interval on 25% of the data (2.12) matches the
   pitch n-gram on 100% (2.14) and beats the LSTM at every fraction; the interval n-gram is 1.6–2.8 bits better than the pitch n-gram
   on rare notes. Direction alone is nearly flat (2.56 → 2.43): little to learn, low ceiling.
3. **But prediction is not generation:** the LSTM's free continuations stay much closer to human statistics at every data size
   (0.19–0.27 vs ≥ 0.47 for n-grams), even with a quarter of the data. Its 64-event memory, not the amount of data, is what keeps register
   and shape under control.
4. **Operating limit:** with fewer than ~70 training performances (≤ 50%), every model's rare-note prediction degrades sharply and LSTM
   runs vary by seed (±0.09 bits at 25%), so Bayati colour and rare degrees are the first casualties of scarce data; adding data
   from more performers (especially the under-represented "Johnny" group) is the most valuable next step.

**External confirmation:** Prof. Joseph Bakarji, reviewing the outputs, commented that improvements could be made with a bigger
dataset ([EXPERT_FEEDBACK.md](EXPERT_FEEDBACK.md)); the curves above quantify that expectation.

## Caveats

- Every LSTM run reached the 16-epoch cap while still improving (the same budget as LSTM v1); smaller subsets also get fewer gradient
  steps per epoch, so part of the LSTM's small-data loss is budget, not only data.
- Two LSTM replicates per fraction give only a rough spread; generation proxies are one run per cell.
