# Stage 4 results: the randomised-encoding wrapper and a repair at the source

> **Rescored 2026-12-16.** The 5-NN test scores in this file came from a distance formula with a single-precision rounding error. Corrected values: `results/` (scripts `rescore.py`, `reanalyse_after_rescore.py`); old against new: `results/reanalysis_compare.txt`. Subset sizes, validation fitness and decision-tree results are unaffected.

Run on 2026-12-11. Stages 1 and 2 are in `RESULTS_stage1.md` and `RESULTS_stage2.md`.

## Summary

- **The wrapper works as a neutraliser.** Under the randomised encoding every optimiser, including the two with a dispersion bias, returns subset sizes that match Binomial(D, 1/2) on the fitness-free landscape.
- **It costs nothing measurable.** About 1 microsecond per mask, and no change in fitness or test macro-F1 for the four symmetric optimisers on any dataset.
- **It does not make a biased optimiser good.** Within one run the pull still points at some mask; the wrapper only makes that mask random.
- **A symmetric box removes the origin pull at the source.** With [−1, 1] and a threshold at 0, grey wolf, sine cosine and AOA have no flip or randomised gap, on the synthetic tasks and on all three intrusion-detection datasets. Grey wolf then finds sparse and dense optima equally well. Sine cosine and AOA stay poor at finding either.
- **The symmetric box does not repair whale or Harris hawks.** They still fail the randomised test on the synthetic tasks.

## Deliverables

| File | Content |
|---|---|
| `encoding_audit.py` | Single file, numpy and scipy only: `RandomisedEncoding`, `audit_fitness_free`, `flip_test` |
| `examples/audit_examples.py` | Audits MEALPY's PSO and grey wolf and a random search; shows the wrapper in a real run |
| `REPORTING_CHECKLIST.md` | 21-item reporting checklist |
| `run_stage4_repair.py` | The experiments below → `results/stage4_*.csv` |

The wrapper is three lines:

```python
perm, z = rng.permutation(D), rng.integers(0, 2, D)
wrapped = lambda m: objective(m[perm] ^ z)   # the optimiser sees `wrapped`
subset  = best_m[perm] ^ z                   # map the answer back
```

## What the wrapper reveals

Fitness-free landscape, D = 100, 500 runs, my implementations, `thr01`. Size shift in null SDs and dispersion ratio, standard encoding against wrapped.

| Optimiser | Shift: standard | Shift: wrapped | Dispersion: standard | Dispersion: wrapped |
|---|---|---|---|---|
| GA | −0.05 | 0.00 | 1.07 | 0.89 |
| Binary PSO | 0.00 | −0.06 | 1.04 | 0.90 |
| PSO | −0.01 | −0.02 | 0.99 | 1.06 |
| DE | −0.04 | −0.06 | 0.97 | 1.07 |
| Grey wolf | −2.12 | +0.02 | 1.47 | 0.92 |
| Sine cosine | −5.35 | +0.08 | 4.09 | 1.09 |
| AOA | −5.83 | −0.06 | 3.40 | 0.93 |
| Whale | −1.00 | −0.03 | 32.97 | 1.00 |
| Harris hawks | −2.45 | +0.09 | 21.52 | 0.99 |

No wrapped row departs from the null at D = 50 or D = 100 (smallest p 0.059 for the mean and 0.074 for the dispersion, uncorrected, over 18 rows). This is expected: on a landscape without structure the random polarity makes every returned bit a fair coin whatever the optimiser does.

The difference between the standard and wrapped rows is the diagnostic. On a real objective it is the randomised gap reported in Stages 1 and 2.

The same audit through `encoding_audit.py` on MEALPY at D = 60 (100 runs): grey wolf on [0, 1] shifts by −1.00 null SD (p ≈ 10⁻²³) and by +0.06 when wrapped; PSO and random search show nothing either way.

## What the wrapper costs

- **Time:** 0.37 microseconds per mask at D = 40 and 1.07 at D = 300, on top of the objective. One 5-NN evaluation in Stage 2 takes on the order of a millisecond.
- **Performance of symmetric optimisers:** on the three intrusion-detection datasets the randomised-minus-standard gap for GA, binary PSO, PSO and DE is between −0.0014 and +0.0011 in fitness and between −0.0033 and +0.0071 in test macro-F1, none significant (Stage 2, all adjusted p = 1). On the synthetic tasks GA and binary PSO find the exact optimum in 100% of runs under every encoding.
- **Performance of biased optimisers:** this is where the wrapper has a price, and the price is the hidden prior. Grey wolf on the 5-of-40 task drops from 100% exact optimum to 8% when wrapped; on the 35-of-40 task it rises from 3% to 18%.

## Repair at the source: a box symmetric about the threshold

`thr_sym` is the box [−1, 1] with bit = x > 0, so the origin sits on the threshold and a pull towards it favours neither 0 nor 1.

### Synthetic tasks

Share of runs returning the exact optimum, standard / flipped / randomised, 200 runs, D = 40.

| Optimiser | Box | Sparse, 5 of 40 | Dense, 35 of 40 |
|---|---|---|---|
| Grey wolf | [0, 1] | 100% / 2% / 8% | 3% / 31% / 18% |
| Grey wolf | [−1, 1] | 85% / 83% / 76% | 84% / 84% / 88% |
| AOA | [0, 1] | 82% / 5% / 16% | 11% / 38% / 18% |
| AOA | [−1, 1] | 11% / 12% / 12% | 17% / 13% / 13% |
| Sine cosine | [0, 1] | 100% / 0% / 0% | 0% / 4% / 0% |
| Sine cosine | [−1, 1] | 2% / 0% / 0% | 2% / 0% / 0% |
| Whale | [−1, 1] | 37% / 35% / 0% | 1% / 0% / 0% |
| Harris hawks | [−1, 1] | 66% / 63% / 1% | 9% / 8% / 0% |

- **Grey wolf is repaired.** One box gives 76–88% on both task types. On [0, 1] it was near 100% on one and near 0% on the other.
- **AOA and sine cosine become symmetric and weak.** Their success on sparse tasks under [0, 1] came from the pull, not from search.
- **Whale and Harris hawks are not repaired.** The flip gap is gone but the randomised gap remains (66% → 1% for Harris hawks). Their bias comes from shared scalar coefficients; the fix shown in Stage 1 is to draw the coefficients per dimension.

### Intrusion-detection data

Symmetric box, 30 seeds, same protocol as Stage 2. Mean features returned, standard / randomised / flipped; in brackets the standard-encoding size under [0, 1] from Stage 2.

| Optimiser | UNSW-NB15 (42) | TON_IoT (40) | CICIoT2023 (39) |
|---|---|---|---|
| Grey wolf | 17.6 / 18.3 / 17.3 (12.6) | 10.3 / 10.6 / 9.8 (8.6) | 17.5 / 17.7 / 16.9 (13.6) |
| AOA | 19.0 / 18.4 / 19.6 (8.7) | 13.3 / 14.4 / 13.2 (7.7) | 18.4 / 17.8 / 19.5 (11.6) |
| Sine cosine | 18.7 / 19.0 / 18.3 (8.1) | 14.0 / 13.5 / 13.5 (8.1) | 19.7 / 19.2 / 18.5 (10.8) |
| Whale | 17.0 / 18.6 / 17.2 (19.0) | 13.5 / 15.2 / 14.5 (17.9) | 22.4 / 18.5 / 21.3 (21.4) |
| Harris hawks | 15.8 / 19.5 / 17.2 (19.0) | 11.7 / 14.4 / 12.8 (16.0) | 19.5 / 17.9 / 22.8 (19.8) |
| GA, for reference | 17.0 | 10.0 | 17.7 |

- **No encoding gap remains.** Across the 30 optimiser × dataset × encoding cells no gap in size, fitness or macro-F1 is significant (smallest adjusted p 0.12).
- **The "fewest features" advantage disappears.** Grey wolf, AOA and sine cosine now return about as many features as the GA.
- **Fitness does not get worse.** Against the [0, 1] box, validation fitness improves significantly for sine cosine on TON_IoT and CICIoT2023, for whale on TON_IoT and UNSW-NB15 and for Harris hawks on UNSW-NB15 and CICIoT2023, and does not change significantly elsewhere.
- **Test macro-F1 moves with the dataset, as in Stage 2.** For sine cosine it rises by 0.020 on CICIoT2023 and falls by 0.022 on UNSW-NB15 (adjusted p 0.0001 and 0.029); nothing else is significant.

## What this does not show

- The symmetric-box experiments use my implementations only.
- The per-dimension coefficient fix for whale and Harris hawks was tested on the fitness-free landscape in Stage 1, not on the tasks or the real data.
- An explicit sparsity prior (sparse initialisation) given equally to every method was not tested; item 21 of the checklist rests on the sparse random search results only.
- The checklist is a draft and has not been tried on published papers; that is Stage 3.

## Next step

Stage 3, the literature coding. It needs a written protocol and a second human coder for the agreement statistic.
