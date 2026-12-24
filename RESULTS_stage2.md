# Stage 2 results: consequence study on intrusion-detection data

> **Rescored 2026-12-16.** The 5-NN test scores in this file came from a distance formula with a single-precision rounding error. Corrected values: `results/` (scripts `rescore.py`, `reanalyse_after_rescore.py`); old against new: `results/reanalysis_compare.txt`. Subset sizes, validation fitness and decision-tree results are unaffected.

Run on 2026-12-10. Stage 1 is in `RESULTS_stage1.md`.

## Verdict against the plan's three outcomes

The plan named three outcomes: no bias (stop), bias without a performance gap on real traffic (boundary-condition paper), or both (full paper). The result sits between the second and the third.

- **Subset size:** the encoding alone changes the number of features that grey wolf, sine cosine and AOA return by 6 to 22 features of about 40, on all three datasets, at every size weight and budget tested (Holm-adjusted p ≤ 0.0005 in the main grid). The five control optimisers do not move. The size gaps replicate on MEALPY.
- **Test performance:** the flip gap in macro-F1 is significant after correction only for AOA and sine cosine (on MEALPY, only AOA), on two of three datasets, and it has opposite signs: flipping costs them about 0.03 macro-F1 on UNSW-NB15 and gains them about 0.015–0.02 on CICIoT2023. These gaps are about one seed-to-seed SD. On TON_IoT there is no gap.
- **Worst-class recall:** no significant gap in any cell.
- **Against random search:** no optimiser beats equal-budget uniform random search on test macro-F1 on any dataset, although nearly all beat it on the validation fitness.

So the claim the data support is about attribution: "optimiser X selects fewer features" is, for these three optimisers, a statement about the encoding. Whether the hidden pull helps or hurts depends on whether the dataset rewards small subsets.

![Stage 2 summary](results/fig_stage2_summary.png)

## Data

All three were downloaded from Hugging Face mirrors, not from the owners' sites: `Mireu-Lab/UNSW-NB15` (the training and testing partition), `codymlewis/TON_IoT_network` (`train_test_network.csv`) and `lacg030175/CIC-IoT-2023` (a random subsample). Row counts and class lists match the published descriptions of the first two; the CICIoT2023 file is a third-party subsample with 39 features and an 8-class grouping, and I did not check it against the original.

| Dataset | Rows | Exact duplicates removed | Features (D) | Classes |
|---|---|---|---|---|
| UNSW-NB15 | 257,673 | 36.8% | 42 | 10 |
| TON_IoT (network) | 211,043 | 13.0% | 40 | 10 |
| CICIoT2023 (subsample) | 1,342,314 | 9.2% | 39 | 8 |

Alshahrani et al. report 40% duplicates for UNSW-NB15 and 56% for TON_IoT. The first agrees with mine; the second does not, and the likely reason is that they used a different TON_IoT file.

- **Columns dropped:** record id and binary label (UNSW-NB15); source and destination IP and binary label (TON_IoT); binary label and 34-class label (CICIoT2023).
- **Encoding:** text columns become the frequency rank of their value, so one column stays one feature. Non-negative numeric columns get log1p. Both steps use no labels but do use the whole deduplicated table.
- **Splits:** duplicates are removed first. Then each of 30 seeds draws disjoint stratified samples of 1000 training, 400 validation and 4000 test rows, with a floor per class. Standardisation uses the training rows.

## Protocol

- **Wrapper:** 5-NN; fitness = (1 − w) × validation error + w × |S|/D with w = 0.01; population 30, 100 generations. The test rows are used once, to score the returned subset.
- **Optimisers:** PSO, DE, grey wolf, whale, sine cosine, Harris hawks and AOA under the 0.5 threshold on [0, 1]; GA and binary PSO on bits. My implementations of the original algorithms.
- **Encodings:** standard, flipped (1 means "drop"), shuffled columns, randomised (shuffled plus a random flip per column). Every optimiser sees the same rows at a given seed, so all comparisons are paired by seed.
- **Baselines:** all features; mutual-information filter at the returned size; 10 random subsets at the returned size per seed (300 per size); uniform random search and sparse random search (inclusion probability 0.25 and 0.125) at the same budget.
- **Tests:** Wilcoxon signed-rank on seed-paired differences, Holm correction within each metric across the 81 optimiser × dataset × encoding cells.
- **Sweeps:** w = 0 and w = 0.1 at 100 generations, and w = 0.01 at 30 generations, standard against flipped.

5-NN on 1000 training rows is a weak classifier for these tasks: with all features, test macro-F1 is 0.42 (UNSW-NB15), 0.88 (TON_IoT) and 0.57 (CICIoT2023). The absolute scores are not comparable with the literature.

## Subset size

Mean features returned over 30 seeds: standard / shuffled / randomised / flipped.

| Optimiser | UNSW-NB15 (42) | TON_IoT (40) | CICIoT2023 (39) |
|---|---|---|---|
| GA | 17.0 / 17.3 / 16.6 / 16.8 | 10.0 / 9.7 / 9.8 / 10.2 | 17.7 / 17.2 / 16.8 / 17.0 |
| Binary PSO | 16.6 / 17.3 / 16.7 / 16.8 | 10.2 / 9.6 / 9.5 / 9.6 | 17.3 / 16.5 / 16.8 / 17.0 |
| PSO | 19.1 / 19.0 / 18.5 / 20.3 | 13.8 / 13.5 / 13.9 / 14.0 | 18.2 / 18.1 / 17.9 / 17.7 |
| DE | 19.1 / 17.4 / 17.9 / 17.5 | 10.9 / 10.5 / 10.4 / 11.1 | 17.3 / 17.5 / 17.9 / 17.4 |
| Whale | 19.0 / 20.0 / 20.6 / 20.9 | 17.9 / 17.7 / 18.2 / 18.6 | 21.4 / 21.7 / 20.0 / 22.0 |
| Harris hawks | 19.0 / 18.4 / 20.3 / 22.8 | 16.0 / 15.8 / 18.0 / 20.3 | 19.8 / 19.9 / 19.9 / 23.0 |
| Grey wolf | 12.6 / 12.4 / 17.7 / 22.6 | 8.6 / 8.7 / 12.9 / 17.0 | 13.6 / 14.1 / 18.5 / 22.2 |
| AOA | 8.7 / 8.6 / 18.1 / 25.4 | 7.7 / 7.8 / 10.8 / 13.7 | 11.6 / 11.1 / 17.4 / 23.3 |
| Sine cosine | 8.1 / 7.7 / 19.9 / 29.8 | 8.1 / 8.3 / 16.3 / 24.4 | 10.8 / 11.5 / 20.3 / 26.8 |

- **Flip and randomised gaps:** significant for grey wolf, sine cosine and AOA on every dataset (adjusted p ≤ 0.0005). Harris hawks gains 3–4 features under the flip, which does not survive correction. Whale, PSO, DE, GA and binary PSO show nothing.
- **Shuffled columns:** no gap for any optimiser (largest absolute change 1.7 features, all adjusted p = 1). This is the order-gap test the plan asked for, and it agrees with the atlas finding of no position effect.
- **The ranking reverses.** Under the standard encoding the three "fewest features" optimisers on UNSW-NB15 are sine cosine, AOA and grey wolf. Under the flipped encoding they are the three largest, and GA and binary PSO are the smallest.

### With no size term at all

With w = 0 the fitness is validation error only, so nothing in the objective asks for a small subset. Mean features returned, standard / flipped:

| Optimiser | UNSW-NB15 | TON_IoT | CICIoT2023 |
|---|---|---|---|
| GA | 20.5 / 20.4 | 19.8 / 21.0 | 20.7 / 20.4 |
| PSO | 21.5 / 20.9 | 21.3 / 20.4 | 20.9 / 21.0 |
| Grey wolf | 16.5 / 26.3 | 18.2 / 22.7 | 16.0 / 25.1 |
| AOA | 11.7 / 30.7 | 12.8 / 29.0 | 14.0 / 29.1 |
| Sine cosine | 10.5 / 31.6 | 14.8 / 27.1 | 12.8 / 28.5 |

The controls return about half of the features, as expected when size is free. Sine cosine and AOA return a quarter to a third under the standard encoding and about three quarters under the flipped one. Their feature reduction here comes entirely from the encoding.

## Test performance

Flipped minus standard, test macro-F1, mean over 30 seeds. Holm-adjusted p in brackets where below 0.05; seed-to-seed SD is 0.023–0.032 (UNSW-NB15), 0.011–0.017 (TON_IoT) and 0.017–0.023 (CICIoT2023).

| Optimiser | UNSW-NB15 | TON_IoT | CICIoT2023 |
|---|---|---|---|
| AOA | −0.032 (0.002) | +0.001 | +0.014 (0.003) |
| Sine cosine | −0.028 (0.002) | +0.003 | +0.020 (0.003) |
| Grey wolf | −0.011 | +0.002 | +0.007 |
| Harris hawks | +0.001 | +0.002 | −0.003 |
| Whale | +0.001 | −0.003 | −0.003 |
| PSO, DE, GA, binary PSO | −0.007 to +0.003 | +0.001 to +0.004 | −0.006 to +0.001 |

- **The sign follows the dataset.** On UNSW-NB15 small subsets generalise better (sparse random search with p = 0.125 reaches 0.462 against 0.455 for uniform random search), so the hidden pull helps and removing it hurts. On CICIoT2023 small subsets are worse (0.532 against 0.560), so the pull hurts and removing it helps.
- **The pattern holds across the sweeps.** For AOA and sine cosine the gap on UNSW-NB15 is −0.021 to −0.032 and on CICIoT2023 +0.013 to +0.033 in all four settings of weight and budget. It is significant after correction in 13 of those 16 cells.
- **Randomised encoding:** gaps have the same sign and about half to three quarters of the size; none survives correction (smallest adjusted p 0.11).
- **Worst-class recall:** no cell is significant. The rarest class is close to undetectable for every method on UNSW-NB15 (about 0.07) and CICIoT2023 (about 0.02).

### Validation fitness

At w = 0.01 the flip gap in fitness is significant only for sine cosine on UNSW-NB15 (+0.011, adjusted p 0.0007). At w = 0.1 it is significant for grey wolf, sine cosine and AOA on all three datasets, except AOA on CICIoT2023 (gaps +0.006 to +0.042). The plan expected the bias to matter most when the error term is flat and the budget short. The first half holds; the second does not: at 30 generations the gaps are no larger than at 100.

## The same grid on MEALPY 3.0.3

Same data, splits, seeds, fitness and budget; MEALPY's optimisers with library defaults (2520 runs). Mean features returned, standard / shuffled / randomised / flipped:

| Optimiser | UNSW-NB15 (42) | TON_IoT (40) | CICIoT2023 (39) |
|---|---|---|---|
| PSO | 18.5 / 17.6 / 18.1 / 18.4 | 11.8 / 12.3 / 12.5 / 11.7 | 17.8 / 17.4 / 18.1 / 17.6 |
| DE | 19.7 / 19.8 / 18.6 / 19.3 | 15.8 / 15.8 / 15.9 / 15.1 | 19.5 / 18.5 / 19.1 / 18.4 |
| Whale | 18.5 / 20.5 / 20.8 / 18.8 | 21.0 / 21.0 / 18.8 / 19.1 | 24.8 / 23.6 / 19.3 / 21.4 |
| Harris hawks | 18.0 / 17.7 / 21.0 / 24.1 | 18.4 / 17.0 / 19.2 / 19.6 | 20.0 / 21.4 / 20.3 / 24.1 |
| Grey wolf | 12.6 / 13.0 / 18.1 / 21.6 | 9.1 / 9.2 / 13.2 / 15.0 | 14.7 / 15.1 / 18.0 / 20.8 |
| AOA | 9.1 / 8.6 / 17.4 / 24.8 | 8.1 / 8.3 / 11.2 / 13.9 | 10.8 / 10.9 / 17.8 / 22.9 |
| Sine cosine | 14.8 / 15.1 / 19.7 / 22.8 | 12.7 / 12.5 / 16.3 / 19.2 | 16.3 / 15.9 / 19.7 / 22.2 |

- **Size gaps replicate.** Grey wolf, sine cosine and AOA have significant flip gaps (adjusted p = 0.0001) and randomised gaps (adjusted p ≤ 0.004) on all three datasets. PSO, DE and whale have none, and Harris hawks' gains of 1–6 features do not survive correction. No optimiser has a shuffled-column gap.
- **Sine cosine's gap is smaller than in my code**, 6–8 features against 16–22, as the greedy-step ablation predicted. Grey wolf and AOA are about the same in both.
- **AOA's macro-F1 gap replicates with the same signs:** −0.038 on UNSW-NB15 under the flip (adjusted p < 0.0001) and −0.030 under the randomised encoding (0.0005); +0.017 on CICIoT2023 under the flip (0.026). Nothing on TON_IoT.
- **Sine cosine's macro-F1 gap does not replicate:** −0.009 on UNSW-NB15 and +0.006 on CICIoT2023, same signs as in my code but not significant. Grey wolf: −0.015 and +0.001, not significant.
- **Worst-class recall:** no significant gap.

So on a public library the size result holds for three optimisers and the performance result holds for one.

## Baselines

Standard encoding, w = 0.01, test macro-F1.

| | UNSW-NB15 | TON_IoT | CICIoT2023 |
|---|---|---|---|
| All features | 0.423 | 0.878 | 0.568 |
| Uniform random search | 0.455 | 0.886 | 0.560 |
| Sparse random search, p = 0.25 | 0.458 | 0.882 | 0.544 |
| Sparse random search, p = 0.125 | 0.462 | 0.875 | 0.532 |
| GA | 0.449 | 0.886 | 0.564 |
| Grey wolf | 0.461 | 0.885 | 0.561 |
| AOA | 0.468 | 0.882 | 0.554 |
| Sine cosine | 0.464 | 0.883 | 0.546 |
| PSO | 0.436 | 0.885 | 0.562 |

- **Random search at equal budget:** no optimiser is significantly better on test macro-F1 on any dataset (every positive difference has adjusted p = 1; PSO on UNSW-NB15 is significantly worse). Most are significantly better on validation fitness. The extra fitness does not transfer to the test rows.
- **Sparse random search:** on UNSW-NB15 it matches grey wolf, sine cosine and AOA (differences −0.001 to +0.006, not significant) and is significantly better than PSO and Harris hawks. On CICIoT2023 it is worse than everything except sine cosine. This is the same dataset dependence as the flip gap, which supports reading the three optimisers' behaviour as a sparsity prior.
- **Matched-size random subsets:** every method beats them on every dataset (adjusted p < 0.001), by 0.03–0.12 on UNSW-NB15 and CICIoT2023 and 0.10–0.30 on TON_IoT.
- **Mutual-information filter at matched size:** the wrappers are better by 0.02–0.04 on CICIoT2023 (all significant) and by about 0.01 on TON_IoT (about half significant). On UNSW-NB15 the GA, binary PSO, DE and grey wolf are significantly better (0.03) and the rest are not.

## Stability across seeds

Mean pairwise Jaccard index of the returned subsets across the 30 seeds, standard / flipped: sine cosine 0.24 / 0.58 (UNSW-NB15) and 0.22 / 0.53 (CICIoT2023); AOA 0.22 / 0.49 and 0.26 / 0.48; GA 0.33 / 0.33 and 0.38 / 0.36. Each seed uses different rows, so this mixes data and optimiser variation, and larger subsets overlap more by construction. A size-corrected stability index is needed before this is reported.

## Second classifier: decision tree (2026-12-12)

`run_stage2_clf2.py` repeats the main grid (3510 runs, own implementations) with CART (scikit-learn defaults) in the wrapper and for the test score; same rows, seeds and budget.

Mean features returned, standard / shuffled / randomised / flipped:

| Optimiser | UNSW-NB15 | TON_IoT | CICIoT2023 |
|---|---|---|---|
| GA | 19.5 / 18.6 / 19.8 / 19.3 | 16.9 / 15.6 / 16.6 / 16.2 | 20.1 / 20.4 / 19.4 / 19.3 |
| Binary PSO | 19.4 / 19.4 / 19.1 / 19.3 | 17.1 / 16.3 / 16.1 / 15.9 | 20.8 / 20.4 / 19.8 / 20.5 |
| PSO | 21.3 / 21.1 / 19.4 / 19.6 | 19.0 / 18.4 / 19.1 / 18.8 | 20.5 / 20.7 / 20.9 / 20.1 |
| DE | 20.2 / 19.9 / 18.6 / 20.0 | 17.1 / 17.6 / 17.4 / 18.1 | 19.8 / 20.8 / 20.0 / 19.4 |
| Whale | 21.2 / 20.4 / 21.3 / 21.9 | 23.7 / 25.3 / 20.1 / 25.0 | 24.3 / 24.5 / 21.0 / 26.3 |
| Harris hawks | 19.2 / 19.0 / 21.9 / 25.1 | 21.3 / 23.0 / 21.3 / 23.8 | 21.9 / 23.4 / 21.0 / 27.1 |
| Grey wolf | 13.8 / 13.8 / 20.0 / 23.8 | 14.1 / 13.5 / 17.1 / 22.0 | 16.1 / 15.3 / 21.3 / 25.3 |
| AOA | 9.9 / 9.5 / 20.7 / 31.7 | 9.4 / 9.9 / 18.3 / 27.6 | 12.0 / 13.8 / 20.2 / 29.8 |
| Sine cosine | 9.8 / 9.2 / 21.3 / 30.6 | 9.8 / 9.9 / 19.6 / 29.6 | 12.1 / 11.7 / 20.9 / 29.9 |

- **Size: replicates.** Grey wolf, sine cosine and AOA gain 8 to 22 features under the flip on every dataset (Holm p < 0.001); nobody else has a significant gap. Randomised encoding: significant in 8 of 9 cells (not grey wolf on TON_IoT, p = 0.079).
- **Macro-F1 flip gap: partly replicates.** AOA -0.022 on UNSW-NB15 (p < 0.001), +0.021 on CICIoT2023 (p = 0.011), and a new +0.007 on TON_IoT (p = 0.016). Sine cosine +0.012 on CICIoT2023 (p = 0.001); its UNSW-NB15 gap (-0.011) is no longer significant.
- **Worst-class recall:** no significant gap.
- **Random search:** no optimiser is significantly better than uniform random search on test macro-F1; AOA is significantly worse on CICIoT2023 (-0.018, p = 0.021).
- **Not run with the tree:** sweeps, MEALPY, symmetric box.

Files: `results/stage2_runs_dt.csv`, `stage2_summary_dt.csv`, `stage2_gaps_dt.csv`, `stage2_baselines_dt.csv`.

## What this does not show

- The UNSW-NB15 and TON_IoT files are byte-identical to the owners' files (checked 2026-12-12, `data/PROVENANCE.md`). CICIoT2023 is a third-party subsample with a class grouping I did not verify, and should be reproduced on the owners' files.
- Each seed uses 1000 training rows and a simple classifier (5-NN or one decision tree). Results with a stronger classifier or more rows may differ; in particular the macro-F1 gaps may shrink or grow.
- The size-weight and budget sweeps and the random-search baselines were run on my implementations only.
- The MEALPY runs use library defaults, which differ from the papers' settings for PSO, DE and AOA.
- The named binary variants (Emary et al., Too et al., Xu et al.) are still not implemented.
- The sweeps cover standard against flipped only, with three settings.
- Harris hawks used about 4250 evaluations against 3000 for the others.

## Files

| File | Content |
|---|---|
| `prepare_stage2_data.py` | Cleaning, deduplication, per-seed splits and test baselines → `data/prepared/` |
| `run_stage2_ids.py` | Main grid and sweeps → `results/stage2_runs.csv` (3510 runs), `results/stage2_runs_sweep.csv` (4860 runs), `results/stage2_runs_mealpy.csv` (2520 runs) |
| `analyse_stage2.py` | Summaries, gaps and baselines → `results/stage2_summary*.csv`, `stage2_gaps*.csv`, `stage2_baselines*.csv` |
| `results/fig_stage2_summary.png` | Subset size by encoding and macro-F1 flip gap |

## Next steps

1. Reproduce CICIoT2023 on the owners' files (download form must be filled in by the author). UNSW-NB15, TON_IoT and the second classifier are done.
2. Stage 3, the literature coding, and Stage 4, the randomised-encoding wrapper and reporting checklist.
