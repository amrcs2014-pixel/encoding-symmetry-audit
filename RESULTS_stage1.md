# Stage 1 results: encoding-symmetry audit

Run 10 December 2026. The main tables use my own implementations written from the original papers (`sbias/optimizers.py`). The fitness-free atlas was then repeated on MEALPY 3.0.3 with library default parameters; that cross-check is reported in its own section below. The synthetic tasks and the real-data preview have been run on my implementations only.

## Verdict against the plan's decision rule

The plan said to stop if no optimiser-encoding pair shifts subset size by more than one null standard deviation at realistic D and budget. Five of seven continuous optimisers exceed that under the standard 0.5-threshold encoding, so the project continues. On MEALPY four of the seven exceed it at D ≥ 50 (grey wolf, sine cosine, Harris hawks, AOA), and whale shows the same dispersion bias, so the decision holds on a public library. The size of the effect depends on the implementation: MEALPY's sine cosine shift is about a third of mine.

Three results change the paper's design:

1. **There are two main kinds of bias, and the flip test only detects one.** Grey wolf, sine cosine and arithmetic optimisation (AOA) have a *size* bias toward the origin corner. Whale and Harris hawks mainly have a *dispersion* bias: their bits move together, so they return near-empty and near-full masks. Whale and Harris hawks pass the flip test and fail the randomised-encoding test.
2. **S-shaped transfer does not remove the dispersion bias.** It removes the size bias of grey wolf, sine cosine and AOA, but whale and Harris hawks stay 27 times over-dispersed at D = 100. This holds for a sigmoid centred on the origin (sigmoid(x) on [−6, 6]). The shifted form sigmoid(10(x − 0.5)) on [0, 1], found in published papers during Stage 3, keeps the size bias for all five optimisers (see `RESULTS_stage3.md`).
3. **On real data the subset size follows the encoding, and test accuracy does not move.** Sine cosine returns 7 of 60 features under the standard encoding and 40 under the flipped one, with the same test accuracy.

![Summary](results/fig_stage1_summary.png)

## What changed in the methodology

| Pilot | This run |
|---|---|
| "Returned subset" taken from each optimiser's own bookkeeping | One evaluator records the best mask ever evaluated, identically for every optimiser |
| D = 40, one budget, 200 runs | D = 20, 50, 100, 300; five population/budget settings at D = 100; 500 runs per main row (300 for sensitivity) |
| Means and standard deviations only | Exact binomial test of the mean, Monte Carlo test of the dispersion ratio, per-feature heterogeneity and position-trend tests, Holm correction over all 211 rows |
| Standard and flipped threshold | Three threshold boxes that move the origin relative to the threshold, plus S and V transfer |
| Flip test only | Flip, and the full randomised encoding (random permutation and random flip mask per run) |
| Sparse synthetic task only | Sparse and dense optima (k = 5 or 35 of 40; 10 or 90 of 100) |
| Four optimisers | Adds DE, Harris hawks, AOA, and a one-point-crossover GA |
| No real data | Offline wrapper preview with probe features and an untouched test split |

The three threshold boxes are the mechanism test. `thr01` is [0, 1] with threshold 0.5 (origin = empty set). `thr_neg` is [−1, 0] with threshold −0.5 (origin = full set). `thr_sym` is [−1, 1] with threshold 0 (origin on the threshold). If the bias is an origin pull, it should reverse in the second and vanish in the third.

## Fitness-free landscape

Settings: population 30, 100 generations (3,000 evaluations; Harris hawks uses about 4,260 because it evaluates two dive candidates), 500 runs per row. Size shift is in null standard deviations (√D / 2 features). Dispersion ratio is Var|S| ÷ (D/4); 1 is the null.

Size shift, standard encoding `thr01`:

| Optimiser | D = 20 | D = 50 | D = 100 | D = 300 | Mean size at D = 100 |
|---|---|---|---|---|---|
| Random search | −0.03 | 0.10 | −0.00 | 0.08 | 50.0 |
| GA, uniform crossover | 0.01 | 0.17 | −0.04 | −0.03 | 49.8 |
| GA, one-point crossover | 0.07 | −0.06 | 0.02 | −0.02 | 50.1 |
| Binary PSO | −0.01 | −0.00 | −0.00 | −0.07 | 50.0 |
| PSO | 0.03 | −0.04 | −0.01 | 0.03 | 49.9 |
| DE | −0.13 | 0.02 | 0.06 | −0.10 | 50.3 |
| Whale | −0.38 | −0.46 | −1.00 | −1.20 | 45.0 |
| Grey wolf | −0.88 | −1.57 | −2.12 | −3.60 | 39.4 |
| Harris hawks | −0.82 | −1.85 | −2.45 | −3.79 | 37.8 |
| Sine cosine | −1.99 | −3.88 | −5.35 | −9.23 | 23.3 |
| AOA | −2.14 | −4.06 | −5.83 | −10.23 | 20.9 |

The shift grows with D for every biased optimiser. At D = 100, 88% of sine cosine runs and 94% of AOA runs return a subset smaller than the 0.5th percentile of uniform masks.

Mechanism test at D = 100 (size shift):

| Optimiser | `thr01` | `thr_neg` | `thr_sym` | S transfer | V transfer |
|---|---|---|---|---|---|
| Grey wolf | −2.12 | +2.12 | −0.03 | −0.00 | 0.10 |
| Sine cosine | −5.35 | +5.60 | 0.08 | 0.00 | 0.01 |
| AOA | −5.83 | +8.98 | 0.02 | 0.00 | 0.03 |
| Whale | −1.00 | +0.86 | 0.16 | 0.14 | −0.01 |
| Harris hawks | −2.45 | +1.33 | −0.37 | −0.35 | 0.05 |
| PSO | −0.01 | −0.09 | −0.03 | 0.03 | −0.03 |
| DE | 0.06 | −0.07 | −0.10 | 0.07 | −0.00 |

The shift reverses when the origin becomes the full-set corner and disappears when the origin sits on the threshold. Grey wolf and sine cosine mirror almost exactly. AOA is stronger toward the full set (mean 94.9 of 100) than toward the empty set (20.9). Harris hawks keeps a negative shift under `thr_sym` and S that reaches −1.3 and −1.8 null SDs at D = 300, so it has a second, smaller asymmetry that the origin does not explain.

Dispersion ratio at D = 100:

| Optimiser | `thr01` | `thr_sym` | S transfer | V transfer |
|---|---|---|---|---|
| Whale | 33.0 | 32.7 | 27.4 | 1.11 |
| Harris hawks | 21.5 | 29.6 | 27.6 | 0.96 |
| Sine cosine | 4.09 | 0.99 | 0.89 | 1.02 |
| AOA | 3.40 | 1.09 | 1.04 | 0.99 |
| Grey wolf | 1.47 | 1.06 | 0.92 | 0.97 |
| PSO, DE, GA, binary PSO, random search | 0.99–1.07 | | | |

Whale and Harris hawks over-dispersion grows roughly in proportion to D (ratio about 100 at D = 300) and is present under every encoding except V. Both draw their random coefficients once per individual and apply them to every dimension; the ablation below confirms this as the cause for whale and as the main cause for Harris hawks.

No configuration showed per-feature heterogeneity or a position trend after correction (all Holm-adjusted p ≥ 0.057). On this landscape the biases are about subset size, not feature position.

Budget and population at D = 100, `thr01` (size shift):

| Optimiser | 30 × 30 | 10 × 100 | 30 × 100 | 100 × 100 | 30 × 300 | 30 × 1000 |
|---|---|---|---|---|---|---|
| Grey wolf | −1.37 | −2.11 | −2.12 | −2.12 | −2.82 | −3.44 |
| Sine cosine | −3.54 | −5.49 | −5.35 | −5.33 | −6.60 | −7.42 |
| AOA | −4.31 | −5.88 | −5.83 | −5.84 | −6.82 | −7.36 |
| Whale | −0.84 | −1.24 | −1.00 | −0.72 | −1.47 | −1.85 |
| Harris hawks | −2.71 | −2.22 | −2.45 | −1.73 | −2.84 | −2.94 |

The shift grows with the number of generations and barely depends on population size. The plan expected the bias to matter most at short budgets; on the fitness-free landscape it is the opposite.

### Cross-check on MEALPY 3.0.3

Same landscape, encodings, population and generations; 200 runs per row (100 for the two budget rows); library default parameters. The V transfer is not available through MEALPY because it needs parent state. Size shift in null SDs, MEALPY / mine:

| Optimiser, `thr01` | D = 20 | D = 50 | D = 100 | D = 300 |
|---|---|---|---|---|
| PSO | 0.10 / 0.03 | 0.05 / −0.04 | 0.00 / −0.01 | 0.04 / 0.03 |
| DE | −0.09 / −0.13 | 0.01 / 0.02 | −0.13 / 0.06 | −0.02 / −0.10 |
| Grey wolf | −0.56 / −0.88 | −1.01 / −1.57 | −1.32 / −2.12 | −2.23 / −3.60 |
| Sine cosine | −0.66 / −1.99 | −1.11 / −3.88 | −1.57 / −5.35 | −2.99 / −9.23 |
| Harris hawks | −0.98 / −0.82 | −2.25 / −1.85 | −3.37 / −2.45 | −5.00 / −3.79 |
| AOA | −2.07 / −2.14 | −3.95 / −4.06 | −5.62 / −5.83 | −9.81 / −10.23 |
| Whale | 0.62 / −0.38 | 0.51 / −0.46 | 0.29 / −1.00 | 0.73 / −1.20 |

What agrees:

- **AOA** matches almost exactly under `thr01`, `thr_neg` and S.
- **Grey wolf and sine cosine** have the same sign, the same mirror under `thr_neg` (+1.39 and +1.74 at D = 100), and no shift under `thr_sym` or S. The shift still grows with D and with generations (grey wolf −0.84, −1.32, −1.67 at 30, 100, 300 generations).
- **Dispersion of whale and Harris hawks** is as large or larger: at D = 100 the ratio is 38–43 for whale and 20–29 for Harris hawks under every encoding, S transfer included.
- **PSO and DE** are clean in all 36 rows, and no row shows a position effect (all adjusted p ≥ 0.49).

What differs:

- **Sine cosine and grey wolf are weaker in MEALPY**, by factors of about 3.4 and 1.6 at D = 100. Reading the source, MEALPY's `OriginalSCA`, `OriginalGWO` and `OriginalWOA` keep a parent unless the child is better. The original algorithms replace every position unconditionally. On a fitness-free landscape that greedy step freezes the population as the run goes on, which slows the drift to the origin. The greedy ablation below confirms this for grey wolf and for most of the sine cosine difference.
- **Whale's mean shift is not robust.** MEALPY gives small positive values and mine gives negative ones. With a dispersion ratio near 40 and 200 runs the standard error is about 0.45 null SDs, so the MEALPY values are within noise of zero. Only whale's dispersion bias should be claimed.
- **Harris hawks is not mirrored.** MEALPY gives −3.37 under `thr01` and +0.07 under `thr_neg` at D = 100, and −1.44 under `thr_sym`. It has a pull toward small subsets that is not an origin pull. MEALPY's version also uses about 5,520 evaluations against my 4,260.
- **AOA under `thr_sym` collapses in MEALPY** (mean size 4.9 of 100; mine 50.1). MEALPY's default μ is 0.5, so the scale term (ub − lb)·μ + lb is exactly 0 on [−1, 1]. Exploration moves then land exactly on the threshold, and the strict rule `x > 0` decodes them all as 0. My runs used μ = 0.499 (the original article states 0.5; correction of 2026-12-12), which avoids the tie. This is a third route to a size bias: the tie rule at the threshold. The tie ablation below reproduces it.

### Mechanism ablations

Run on my implementations (`run_stage1c_ablations.py`), 500 runs per row, same settings as the atlas. Each ablation changes one thing.

**A. Greedy step.** "Greedy" keeps a parent unless the child is better. Size shift in null SDs under `thr01`:

| Optimiser | D = 20 | D = 50 | D = 100 | D = 300 | MEALPY at D = 100 |
|---|---|---|---|---|---|
| Grey wolf, original | −0.88 | −1.57 | −2.12 | −3.60 | |
| Grey wolf, greedy | −0.69 | −0.97 | −1.37 | −2.36 | −1.32 |
| Sine cosine, original | −1.99 | −3.88 | −5.35 | −9.23 | |
| Sine cosine, greedy | −1.04 | −1.64 | −2.42 | −4.22 | −1.57 |

The greedy step explains the whole grey wolf difference from MEALPY and about three quarters of the sine cosine difference; the rest of the sine cosine gap is unexplained. Both greedy variants still mirror under `thr_neg` (+1.35 and +2.40 at D = 100). Greedy selection weakens the size bias and does not remove it. It does nothing to whale's dispersion (ratio 35.9 against 33.0 at D = 100).

**B. Shared scalar coefficients.** Dispersion ratio at D = 100:

| Variant | `thr01` | `thr_sym` | S transfer |
|---|---|---|---|
| Whale, original (A, C, p, l one draw per whale) | 33.0 | 32.7 | 27.4 |
| Whale, A and C per dimension | 9.8 | 8.0 | 7.9 |
| Whale, all four per dimension | 1.66 | 0.94 | 1.04 |
| Harris hawks, original | 21.5 | 29.6 | 27.6 |
| Harris hawks, coefficients per dimension | 8.4 | 4.2 | 3.6 |

Whale's dispersion bias is caused by its shared coefficients: drawing all four per dimension brings the ratio to the null under `thr_sym` and S at every D (0.93–1.09). With the dispersion gone, whale shows an ordinary origin pull under `thr01` (size shift −1.90 at D = 100, −3.27 at D = 300; none under `thr_sym` or S). For Harris hawks the same change removes most of the over-dispersion but not all (the phase of each hawk is still chosen by one scalar), and it exposes a much stronger size shift under `thr01` (−6.59 at D = 100 against −2.45).

**C. Tie rule at the threshold.** AOA on the symmetric box [−1, 1], size shift in null SDs:

| μ | Decode | D = 20 | D = 50 | D = 100 | D = 300 | Mean size at D = 100 |
|---|---|---|---|---|---|---|
| 0.499 (my code) | x > 0 | −0.07 | 0.02 | 0.02 | 0.00 | 50.1 |
| 0.499 (my code) | x ≥ 0 | −0.05 | −0.00 | 0.01 | 0.05 | 50.1 |
| 0.5 (article and MEALPY default) | x > 0 | −2.97 | −5.79 | −8.89 | −16.00 | 5.6 |
| 0.5 (article and MEALPY default) | x ≥ 0 | +2.97 | +5.77 | +8.90 | +16.05 | 94.5 |

With μ = 0.5 the choice between `>` and `≥` moves the returned subset from 6 to 95 features of 100. This reproduces the MEALPY collapse (4.9) in my code and confirms the cause. Under S transfer μ makes no difference.

### Controls

Random search, both GAs, binary PSO, PSO and DE are the negative controls. Two control rows were flagged after correction: GA at D = 50 (shift 0.17, adjusted p = 0.025) and DE `thr_sym` at D = 20 (−0.16). A replication with new seeds, 2,000 runs and an independent BLAKE2b landscape (`run_stage1_replicate.py`) gave −0.00 and −0.04 for the GA row and 0.00 and −0.01 for the DE row, so both were chance. DE `thr_sym` at D = 100 and 300 stayed slightly negative in the replication (−0.03 to −0.06, unadjusted p from 0.01 to 0.16). That is twenty times below the materiality threshold and I have no explanation for it. The grey wolf, sine cosine, AOA and whale effects reproduced under both hashes.

## Synthetic tasks with a known optimum

Settings: population 30, 100 generations, 200 runs, fitness 0.99 × error + 0.01 × |S|/D. Share of runs that return exactly the optimal subset, D = 40:

| Optimiser (`thr01`) | Sparse (k = 5): standard / flipped / randomised | Dense (k = 35): standard / flipped / randomised |
|---|---|---|
| GA | 100% / 100% / 100% | 100% / 100% / 100% |
| Binary PSO | 100% / 100% / 100% | 100% / 100% / 100% |
| DE | 77.5% / 72.5% / 71.0% | 72.5% / 77.0% / 75.0% |
| Grey wolf | 100% / 2.5% / 9.0% | 3.5% / 32.0% / 19.0% |
| Sine cosine | 99.5% / 0% / 0% | 0% / 4.5% / 0% |
| AOA | 82.0% / 5.0% / 16.0% | 11.0% / 38.5% / 18.0% |

Grey wolf, sine cosine and AOA are good only when the optimum lies in the corner their encoding favours. On the dense task under the standard encoding, sine cosine has a higher mean regret than uniform random search (0.0264 against 0.0192) and finds all relevant features in 0% of runs. The flip and randomised gaps in regret for these three are significant after Holm correction on both D = 40 tasks; GA, binary PSO, PSO and DE show no significant gap anywhere.

Whale and Harris hawks behave differently. Share of runs that keep every relevant feature on the dense tasks:

| Optimiser | D = 40, k = 35: standard / flipped / randomised | D = 100, k = 90: standard / flipped / randomised |
|---|---|---|
| Whale, `thr01` | 100% / 100% / 0% | 100% / 100% / 0% |
| Whale, S transfer | 100% / 100% / 0% | 100% / 100% / 0% |
| Harris hawks, `thr01` | 91.5% / 100% / 0% | 93.0% / 100% / 0% |
| Harris hawks, S transfer | 100% / 100% / 0% | 100% / 100% / 0% |

Their near-full masks happen to cover a dense optimum under both the standard and the flipped encoding, so the flip gap is zero. Under the randomised encoding the "all bits together" direction points at a random mask and the advantage disappears: mean regret rises from about 0.001 to 0.016–0.028. The paper's test battery therefore needs the randomised encoding (or the dispersion ratio), not the flip alone.

Under S transfer, grey wolf, sine cosine and AOA show no flip or randomised gap, and they are also mediocre on both task types (0–3% exact optimum at D = 40).

The sparse random search baseline did not behave as the plan assumed. With inclusion probability 0.125 it returns small subsets that miss relevant features (8.5% of runs keep all five at D = 40), so its regret is worse than uniform random search. Grey wolf under the randomised encoding (regret 0.0005) still beats every random search (0.0026 at best). Prediction 3 in the plan, that the advantage shrinks to that of a sparse random search, is not supported in that form: what the randomised encoding removes is the gap to the symmetric optimisers (100% → 9% exact optimum against GA's 100%), not all search ability.

### The same tasks on MEALPY 3.0.3

Same tasks, budget and 200 runs per row, MEALPY's optimisers with library defaults, `thr01`. Share of runs returning the exact optimum, standard / flipped / randomised; my implementation in brackets.

| Optimiser | Sparse, 5 of 40 | Dense, 35 of 40 |
|---|---|---|
| Grey wolf | 100% / 3% / 23% (100 / 2 / 9) | 18% / 46% / 29% (4 / 32 / 19) |
| Sine cosine | 25% / 0% / 0% (100 / 0 / 0) | 0% / 28% / 1% (0 / 4 / 0) |
| AOA | 90% / 0% / 18% (82 / 5 / 16) | 2% / 44% / 14% (11 / 38 / 18) |
| PSO | 24% / 23% / 34% (0 / 0 / 0) | 42% / 42% / 42% (0 / 0 / 0) |
| DE | 1% / 0% / 0% (78 / 72 / 71) | 1% / 2% / 0% (72 / 77 / 75) |

Mean subset size on the 10-of-100 task, standard / flipped / randomised: grey wolf 10.0 / 31.0 / 21.5, sine cosine 26.2 / 40.4 / 34.8, AOA 11.3 / 36.9 / 26.5, PSO 26.3 / 26.7 / 26.3, DE 35.2 / 35.0 / 35.2.

- The flip and randomised gaps of grey wolf, sine cosine and AOA are present on MEALPY on all four tasks (Holm-adjusted p < 0.05 in 3 or 4 of 4 tasks for each), and the sign reverses between sparse and dense tasks as in my code.
- PSO and DE show no gap on MEALPY either. Their absolute performance differs from mine because the library defaults differ (DE uses a weighting factor of 0.1), which does not affect symmetry.
- Whale and Harris hawks again mostly pass the flip test (a significant flip gap on 1 of 4 tasks each) and fail the randomised one (3 and 4 of 4): mean size on the 90-of-100 task is 99.2 / 99.5 / 64.9 for whale and 99.6 / 99.7 / 64.6 for Harris hawks.
- Sine cosine's gap is smaller on MEALPY than in my code (10-of-100 task: 26 → 40 features against 11 → 60), in line with the greedy-step ablation.

## Real-data preview

This is not the intrusion-detection study. Data: Wisconsin breast cancer (bundled with scikit-learn), 30 real features plus 30 row-permuted probe copies, D = 60. Per seed: stratified 50/25/25 split, 5-NN wrapper scored on validation, test split used once. 30 seeds, population 30, 100 generations. All 60 features give test accuracy 0.930.

| Optimiser | Features returned: standard / randomised / flipped | Probes selected: standard / flipped | Test accuracy: standard / flipped |
|---|---|---|---|
| GA | 17.2 / 16.2 / 16.2 | 6.8 / 6.0 | 0.939 / 0.938 |
| Binary PSO | 16.6 / 17.3 / 16.8 | 6.8 / 6.8 | 0.928 / 0.935 |
| PSO | 22.6 / 22.8 / 22.5 | 9.6 / 9.4 | 0.933 / 0.931 |
| DE | 22.1 / 22.1 / 22.9 | 8.4 / 9.2 | 0.937 / 0.930 |
| Whale | 25.5 / 26.9 / 21.5 | 11.7 / 9.1 | 0.928 / 0.933 |
| Harris hawks | 19.3 / 27.7 / 31.9 | 7.8 / 14.8 | 0.928 / 0.928 |
| Grey wolf | 11.9 / 21.7 / 29.5 | 3.9 / 12.8 | 0.938 / 0.931 |
| AOA | 7.8 / 23.3 / 32.9 | 2.2 / 16.1 | 0.936 / 0.929 |
| Sine cosine | 7.4 / 26.4 / 40.5 | 1.9 / 18.9 | 0.939 / 0.932 |
| Random search, p = 0.5 / 0.25 / 0.125 | 28.2 / 13.3 / 6.7 | 12.0 / 4.7 / 1.8 | 0.931 / 0.932 / 0.931 |

The size gaps for grey wolf, sine cosine, AOA and Harris hawks are significant after correction (adjusted p ≤ 0.007); no test-accuracy gap is (all adjusted p ≥ 0.29, seed-to-seed SD about 0.02). Under the standard encoding the "fewest features" ranking is sine cosine, AOA, grey wolf; under the randomised encoding it is GA, binary PSO, then grey wolf and DE. A sparse random search with p = 0.125 returns 6.7 features at the same test accuracy as everything else, which is the flat-error regime the plan described. One dataset of 569 rows cannot support more than that.

### The same preview on MEALPY 3.0.3

Same data, splits, budget and 30 seeds, MEALPY's optimisers with library defaults.

| Optimiser | Features returned: standard / randomised / flipped | Probes selected: standard / flipped | Test accuracy: standard / flipped |
|---|---|---|---|
| PSO | 21.5 / 22.7 / 24.1 | 8.9 / 10.7 | 0.933 / 0.929 |
| DE | 23.2 / 24.6 / 24.3 | 9.4 / 9.9 | 0.938 / 0.931 |
| Whale | 25.7 / 29.3 / 18.8 | 10.9 / 8.4 | 0.937 / 0.929 |
| Harris hawks | 21.6 / 28.9 / 31.4 | 9.1 / 14.3 | 0.927 / 0.930 |
| Grey wolf | 13.1 / 20.9 / 25.7 | 5.1 / 10.6 | 0.939 / 0.937 |
| AOA | 6.6 / 21.8 / 33.8 | 1.4 / 16.3 | 0.942 / 0.927 |
| Sine cosine | 19.0 / 25.9 / 31.0 | 6.9 / 12.9 | 0.938 / 0.938 |

- The size gaps of grey wolf, sine cosine and AOA are significant on MEALPY (adjusted p ≤ 0.0002 for both flipped and randomised), and Harris hawks' are too (adjusted p 0.03).
- PSO gains 2.6 features under the flip (adjusted p 0.03), which my PSO did not show; it has no randomised gap.
- AOA loses 0.016 test accuracy under the flip (adjusted p 0.036). No other accuracy gap is significant.
- Sine cosine starts from 19 features on MEALPY against 7 in my code, the greedy-step difference again.

## What this does not show

- The MEALPY reruns use library defaults, which differ from the papers' settings for PSO, DE and AOA.
- The authors' released MATLAB codes have not been run.
- About a quarter of the sine cosine difference between MEALPY and my code is unexplained, and so is the residual over-dispersion and the non-origin pull of Harris hawks.
- Each optimiser was run with one binarisation family at a time; the specific binary variants named in the plan (Emary et al., Too et al., Xu et al.) were not implemented.
- The intrusion-detection study is reported separately in `RESULTS_stage2.md`. The literature coding (Stage 3) was not started.

## Files

| File | Content |
|---|---|
| `sbias/core.py` | Landscapes, encodings, group action, evaluator |
| `sbias/optimizers.py` | Seven continuous and four binary optimisers |
| `sbias/stats.py` | Null tests and Holm correction |
| `run_stage1_atlas.py` | Fitness-free atlas → `results/stage1_atlas.csv` (211 rows); with `--backend mealpy` → `results/stage1_atlas_mealpy.csv` (126 rows) |
| `sbias/mealpy_adapter.py` | Runs the audit on MEALPY's optimisers |
| `run_stage1c_ablations.py` | Greedy, per-dimension and tie-rule ablations → `results/stage1c_ablations.csv` |
| `run_stage1_replicate.py` | Control replication → `results/stage1_replication.csv` |
| `run_stage1b_flip.py` | Synthetic tasks → `results/stage1b_tasks.csv`, `stage1b_gaps.csv`; with argument `mealpy` → `*_mealpy.csv` |
| `run_stage2_preview.py` | Real-data preview → `results/stage2_preview_*.csv`; with argument `mealpy` → `*_mealpy.csv` |

## Next steps

1. Add the named binary variants.
2. Stage 2 is done on my implementations (`RESULTS_stage2.md`); rerun it on MEALPY and on the owners' data files.
3. Stage 3, the literature coding, and Stage 4, the wrapper and checklist.
