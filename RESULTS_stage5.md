# Stage 5 results: published binary variants

> **Rescored 2026-12-16.** The 5-NN test scores in this file came from a distance formula with a single-precision rounding error. Corrected values: `results/` (scripts `rescore.py`, `reanalyse_after_rescore.py`); old against new: `results/reanalysis_compare.txt`. Subset sizes, validation fitness and decision-tree results are unaffected.

Finished 2026-12-14. Code: `sbias/variants.py`, `run_stage5_variants.py`, `run_stage5_tasks_ids.py`, `compare_published_sizes.py`.

## Summary

- **18 of 26 named variants have a material bias** on the fitness-free landscape at D = 100, in both directions: bGWO1, BHHO-S and BAOA-S return too many features; bGWO2, BHHO-V and QBHHO too few. Every variant is clean under the randomised encoding.
- **Subset size follows the encoding on real data.** The flip gap is significant in 18 of 18 cells with 5-NN and in 18 of 18 with the decision tree. Shuffling the columns: 0 of 36.
- **Test macro-F1 changes in few cells.** 5-NN: 3 of 18. Decision tree: 2 of 18. Only QBHHO-Q4 on UNSW-NB15 is confirmed by both classifiers (−0.038 and −0.020).
- **QBHHO-Q4 beats random search on UNSW-NB15.** The gain remains when random search gets the same 4,260 evaluations: +0.031 (5-NN, adjusted p < 0.001), +0.017 (tree, p = 0.006).
- **The BAOA bias depends on bounds that the paper does not state**: present on [0, 1], absent on [−1, 1] and [−6, 6].

## Decision-tree wrapper: features returned (published / randomised / flipped)

| Variant | UNSW-NB15 | TON_IoT | CICIoT2023 |
|---|---|---|---|
| bGWO1 | 29.5 / 21.3 / 12.1 | 26.9 / 19.6 / 12.7 | 28.0 / 20.8 / 13.4 |
| bGWO2 | 13.1 / 20.0 / 25.9 | 12.3 / 18.0 / 22.3 | 15.1 / 21.0 / 24.9 |
| BHHO-S1 | 27.1 / 20.0 / 10.9 | 25.4 / 18.8 / 16.0 | 27.1 / 20.9 / 17.3 |
| QBHHO-Q4 | 10.1 / 20.6 / 31.7 | 12.5 / 20.1 / 27.0 | 13.8 / 21.6 / 28.4 |
| BAOA-S1 | 24.7 / 20.8 / 17.4 | 24.1 / 20.1 / 17.8 | 22.7 / 20.0 / 19.0 |
| BAOA-S1-LF | 24.7 / 20.9 / 16.8 | 23.7 / 21.3 / 17.4 | 24.0 / 21.0 / 17.3 |

The fitness-free, known-optimum and 5-NN tables are in `paper/manuscript_swevo.tex`, Section 7.

## Limits

The authors' programs were not run. bGWO was taken from a restatement (Too et al. 2018). The comparison with published sizes was post hoc. Random search with 4,260 evaluations (`run_stage6b_rs_budget.py`) was added after the results were seen.
