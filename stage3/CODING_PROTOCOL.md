# Stage 3 coding protocol: how published feature-selection papers report encoding and subset size

Version 1, 2026-12-11. Written before any paper was coded.

## Question

Prediction 2 of the plan: papers that use an optimiser–encoding pair with a structural size bias claim a feature-reduction advantage for the optimiser, without the controls that would separate the optimiser from its encoding.

## Sampling frame

1. **Soft Computing set.** OpenAlex, source Soft Computing (S65753830), published 2019 or later, title or abstract matching `"feature selection" AND (metaheuristic OR swarm OR "grey wolf" OR whale OR "harris hawks" OR "sine cosine" OR "arithmetic optimization" OR "particle swarm" OR "genetic algorithm" OR "differential evolution" OR binary OR "nature-inspired" OR optimizer OR "optimization algorithm")`. Retrieved 2026-12-11: 89 records (`frame_soft_computing.csv`).
2. **Outside sample.** OpenAlex, any other source, articles from 2019, open access, title matching `"feature selection" AND (binary OR wrapper) AND ("grey wolf" OR whale OR "harris hawks" OR "sine cosine" OR "arithmetic optimization" OR "particle swarm" OR "salp swarm" OR metaheuristic OR optimizer)`, sorted by citations; the top 30 of 218 (`frame_outside.csv`).

## Eligibility

Include a paper when a population-based metaheuristic searches over feature subsets and the paper reports the outcome of that search. Exclude retraction notes, papers where the metaheuristic only tunes hyperparameters, and feature selection by other means.

Screening codes: `I` include, `X` exclude, `U` cannot be decided from title and abstract (needs full text).

## Access level

Record for each paper which text was read: `published` (publisher or PubMed Central full text), `preprint` (a preprint of the same work; note that it may differ from the published version), or `none`. Papers with access `none` are not coded.

## Codebook

Every field takes a value from its list, or `not stated`. Never infer a value that the paper does not give: if the bounds are not written, the code is `not stated` even when a default is likely. For the fields marked **Q**, copy a supporting quote of at most 20 words and its location (section, equation or table number).

| Field | Values |
|---|---|
| `base_algorithm` | Name of the metaheuristic that does the feature selection in the proposed method (free text) |
| `family` | `GWO`, `WOA`, `HHO`, `SCA`, `AOA`, `PSO`, `GA`, `DE`, `other`; `hybrid` if two or more are combined (list them in `base_algorithm`) |
| `representation` **Q** | `threshold` (continuous position, fixed cut-off), `S_transfer` (sigmoid probability), `V_transfer`, `other_transfer`, `several_transfer` (the paper compares families), `native_binary` (operators act on bits), `not stated` |
| `bounds` **Q** | Search range of a position component for the feature-selection runs, e.g. `[0,1]`, `[-6,6]`; `not applicable` for native binary; `not stated` |
| `decode_rule` **Q** | The rule that turns a position into a bit, as written, e.g. `x > 0.5`, `rand < S(x)`; note whether the comparison is strict; `not stated` |
| `polarity` | `1_selected`, `1_dropped`, `not stated` |
| `initialisation` | `uniform_random`, `sparse`, `other` (describe), `not stated` |
| `fitness_form` **Q** | `weighted_error_size` (α·error + β·size ratio), `accuracy_only`, `multi_objective`, `filter_criterion`, `other` |
| `alpha_beta` | The two weights as numbers, e.g. `0.99, 0.01`; `not applicable`; `not stated` |
| `classifier` | Classifier inside the wrapper (free text) |
| `D_min`, `D_max` | Smallest and largest number of features among the datasets used |
| `pop_size`, `iterations`, `runs` | Numbers, or `not stated` |
| `baseline_random_search` | `yes` / `no`: is an equal-budget random search (or random subsets) among the compared methods? |
| `baseline_symmetric` | `yes` / `no`: is a GA or a binary PSO among the compared methods? |
| `baseline_all_features` | `yes` / `no` |
| `baseline_filter` | `yes` / `no` |
| `encoding_control` | `yes` / `no`: any test in which the encoding is flipped, permuted or randomised, or a fitness-free or structural-bias test of the optimiser |
| `size_reported` | `yes` / `no`: is the number (or ratio) of selected features reported per method? |
| `size_claim` **Q** | `explicit_fewer` (the text claims the proposed method selects fewer features than competitors), `explicit_not_fewer`, `no_claim` |
| `size_attribution` **Q** | What the text credits for the smaller subsets: `algorithm` (search ability, exploration, operators), `fitness_term`, `encoding`, `none`; `not applicable` when `size_claim` is not `explicit_fewer` |
| `test_on_size` | `yes` / `no`: a statistical test applied to subset size |
| `test_on_accuracy` | `yes` / `no`: a statistical test applied to accuracy or fitness |
| `code_available` | `yes` (link given) / `no` |
| `notes` | Anything that affects interpretation, at most 40 words |

## Derived class (assigned after coding, from Stage 1)

- `origin_pull_risk`: family GWO, SCA or AOA (alone or as the position update of a hybrid) with `representation = threshold` on a box whose lower bound is the "not selected" side, e.g. [0, 1] with x > 0.5.
- `dispersion_risk`: family WOA or HHO with any threshold or transfer representation other than a V transfer.
- `audited_clean`: PSO, DE, GA.
- `unaudited`: every other optimiser or representation. Stage 1 says nothing about these.

## Analysis

1. Share of coded papers with each control (`baseline_random_search`, `encoding_control`, `test_on_size`) and each reporting gap (`bounds`, `decode_rule`, `polarity` not stated).
2. `size_claim = explicit_fewer` by derived class.
3. Among `explicit_fewer`, the distribution of `size_attribution`.

No inferential test is planned: the coded set is the open-access subset and is not a random sample.

## Two coders

- Coder 1: Claude (AI), using this protocol, reading the full text.
- Coder 2: a human, independently, on the same papers, filling `second_coder_sheet.csv` without seeing coder 1's values.
- Agreement: Cohen's kappa per categorical field and percent agreement for `bounds`, `decode_rule` and `alpha_beta` after normalising notation. Disagreements are resolved by discussion and the resolved value recorded separately.
