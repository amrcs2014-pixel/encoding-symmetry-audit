# Stage 6 results: 13 UCI datasets

> **Rescored 2026-12-16.** The 5-NN test scores in this file came from a distance formula with a single-precision rounding error. Corrected values: `results/` (scripts `rescore.py`, `reanalyse_after_rescore.py`); old against new: `results/reanalysis_compare.txt`. Subset sizes, validation fitness and decision-tree results are unaffected.

Finished 2026-12-14. 15 optimisers × 3 encodings plus random search, 30 seeds, 5-NN: 17,940 runs. The dataset rule was fixed before the runs and the analysis before they finished (`prepare_uci.py`, `run_stage6_uci.py`, `analyse_stage6.py`).

## Summary

- **The size result generalises.** The flip changes subset size for 10 of 15 optimisers, in the same direction on all 13 datasets (adjusted p = 0.007). They are the ten with the largest shift on the fitness-free landscape, in the predicted direction.
- **GA, binary PSO, PSO and DE are clean**: 0 of 104 cells in size or macro-F1. Whale passes the flip but fails the randomised test on five datasets.
- **Size rankings reverse**: Spearman −0.71 (p = 0.003) between standard and flipped ranks. Sine cosine goes from rank 1.6 to 15.0, bGWO1 from 14.8 to 1.5.
- **Macro-F1: no average effect, real effects on single datasets.** 25 of 195 flip cells and 11 of 195 randomised cells are significant. In all 36 the dataset sets the sign: fewer features are better on splice, arrhythmia and ionosphere; more are better on semeion, landsat, musk1 and soybean.
- **"No optimiser beats random search" is not true in general.** Across datasets none does (all adjusted p ≥ 0.39), but there are 17 significant wins within datasets, mostly splice and arrhythmia, and three losses on semeion. GA, binary PSO and DE are among the winners.

## Post hoc checks (added after the results were seen)

| Question | Answer | File |
|---|---|---|
| Is the Harris hawks advantage only its larger budget (4,260 against 3,000)? | No | `results/stage6b_rs4260_gaps.csv` |
| Do the pulled optimisers still win on splice and arrhythmia when flipped? | Sine cosine, AOA, QBHHO-Q4: no. Grey wolf, bGWO2: on splice only, by 0.02 instead of 0.07 to 0.09 | `results/stage6c_pulled_vs_RS.csv` |
| Does sparse random search explain the gain? | On arrhythmia and ionosphere yes; on splice no | `results/stage6c_sparse_vs_rs.csv`, `results/stage6c_pulled_vs_RS-p12.csv` |

The last answer weakens the claim of the earlier stages: the pull acts like a sparsity prior, but on splice the prior alone does not give the gain.

## Limits

One classifier, one size weight, one budget, own implementations only. Several datasets are small. "Msplice" and "Hillvalley" are my identifications. D > 300 was excluded for computing time.
