# Reporting checklist for metaheuristic feature selection

Draft for the paper, 21 items. Each item names what to report and why; the evidence is in `RESULTS_stage1.md`, `RESULTS_stage2.md` and `RESULTS_stage4.md`. The tools are in `encoding_audit.py`.

## A. State the encoding

1. **Search box and decoding rule.** Give the lower and upper bound, the threshold or transfer function, and the tie rule (`>` or `≥`). With AOA on [−1, 1], library defaults and a threshold at 0, the tie rule alone moves the returned subset from 6 to 95 of 100 features. State what happens to a coordinate that leaves the box (clip, reflect, random value, torus).
2. **Polarity.** Say whether 1 means "keep" or "drop".
3. **Implementation.** Name the library and version, or release the code, and list every parameter that differs from the original paper. Two implementations of the same named algorithm differed by a factor of 3 in size bias here.
4. **Where the returned subset comes from.** Say whether it is the best mask ever evaluated or the final leader after decoding.

## B. Audit the optimiser before using it

5. **Fitness-free size shift.** Run the optimiser, with its encoding, on a landscape with no structure at the dimension and budget of the study (`audit_fitness_free`). Report the shift of the mean subset size in null standard deviations (√D/2) with its exact binomial p-value.
6. **Dispersion ratio.** Report Var|S| / (D/4) from the same runs. A mean test alone misses optimisers that return almost-empty and almost-full masks in equal shares.
7. **Call it material** when the shift exceeds one null standard deviation, or the ratio is above 2 or below 0.5.

## C. Test the encoding on the real objective

8. **Flip test.** Rerun under the flipped encoding with the same data splits and seeds, and report the paired gap in subset size and in the test metric (`flip_test`).
9. **Randomised encoding.** Rerun under a random column order and random polarity per column. An optimiser with a dispersion bias can pass the flip test and fail this one.
10. **Pair by seed and correct for multiplicity.** Use at least 30 seeds, a paired test, and a correction across all optimiser × dataset cells.

## D. Baselines that must be present

11. **Equal-budget uniform random search.** Across 13 UCI datasets no optimiser beat it on average, although some did on single datasets (splice, arrhythmia). Give it as many evaluations as the most expensive optimiser uses.
12. **Sparse random search.** Draw masks with a small inclusion probability (0.25 and 0.125 were used here). It gives random search the sparsity prior that a biased optimiser gets from its encoding.
13. **A symmetric optimiser.** A GA with uniform crossover or binary PSO on bits.
14. **All features, and a filter at matched size.**

## E. Claims

15. **Do not attribute subset size to the algorithm** unless the size survives the flipped and randomised encodings. Report sizes under all three.
16. **Separate validation fitness from test performance.** Report both; fitness gains over random search did not transfer to the test split here.
17. **Report the size weight** and, where the claim is about feature reduction, the result with the size weight set to 0.

## F. Repair

18. **Remove the pull at the source where possible.** For optimisers that contract towards the origin, use a box that is symmetric about the threshold (for example [−1, 1] with threshold 0) and a tie rule checked against item 1. This removed every encoding gap for grey wolf, sine cosine and AOA on three datasets. It does not repair a dispersion bias from shared scalar coefficients (whale, Harris hawks); those need the coefficients drawn per dimension.
19. **After any repair, rerun items 5–9.** A repaired optimiser may also lose performance that came from the hidden prior, so report its results again.
20. **Use the randomised encoding as the default wrapper** when the optimiser cannot be changed. It costs about a microsecond per evaluation and nothing for a symmetric optimiser. It makes the pull uninformative on average; it does not remove it within a single run.
21. **If a sparsity prior is wanted, make it explicit** through sparse initialisation or the size weight, and give the same prior to every method compared.
