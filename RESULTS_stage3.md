# Stage 3: how published papers report encoding and subset size

2026-12-11. First-coder results only. No agreement statistic exists yet: it needs the second (human) coder.

## Verdict

In the 18 papers coded, none tests its optimiser under a changed encoding, none compares against an equal-budget random search, and 14 claim that the proposed method selects fewer features. Twelve of those 14 credit the algorithm's search ability for the smaller subsets. Only two of the 18 fall in a configuration that Stage 1 shows to be biased towards small subsets, so the coded set supports "the controls are absent" much more strongly than "the claims come from biased pairs".

The coded set is small and is not a random sample: it is what could be read in open-access form. Read every count below as a description of these 18 papers.

## What was coded

| | Soft Computing | Outside (top-cited) | Total |
|---|---|---|---|
| Records in the frame | 89 | 218 | |
| Screened as eligible from title | 42 (42 more undecided, 5 excluded) | top 30 by citations listed | |
| Full text attempted | 8 (every eligible record with an open copy) | 16 (ranks 1–16) | 24 |
| Coded | 7 | 11 | 18 |
| Not accessible | 1 | 5 | 6 |

- Of the 18 coded, 12 were read as the published text and 6 as a preprint (S4, S5, S7, S8, O5, O13). A preprint can differ from the published version.
- Not coded: S3 (the preprint file holds only the abstract), O1, O4, O11, O12 (IEEE Xplore refused automated requests and no other copy was found), O9 (ScienceDirect showed a captcha). All five outside papers are open access and open in a normal browser.
- Seven IEEE Access and Cognitive Computation papers were read from copies of the publisher PDF on other hosts (SciSpace, an NTNU page, ResearchGate, Academia.edu). The URL read is in each `stage3/coded/*.json`; the second coder should read the same copy.
- 34 of the 42 eligible Soft Computing papers are closed access and were not attempted.
- The coding was done by AI sub-agents following `CODING_PROTOCOL.md`. I checked the quotes of S1 and S2 against the PubMed Central text and they match. On 2026-12-12 a second pass re-read the other 16 against their sources: every quote was found for 15 papers, O5 could not be reopened, and one record changed (S8: representation and bounds from native binary / not applicable to not stated). Two borderline points were left as coded: O3 as PSO (it borrows DE operators) and O6 initialisation. Per-paper results are in `stage3/verify/`.

## Reporting gaps

| Item | Papers | of 18 |
|---|---|---|
| Search bounds not stated | 11 | 61% |
| Decode rule not stated | 4 | 22% |
| Polarity (does 1 mean selected?) not stated | 6 | 33% |
| Initialisation distribution not stated | 15 | 83% |
| Code available | 1 | 6% |

Initialisation: 10 papers say nothing and 5 say only "random".

Polarity matters: S1 (binary AOA) states that 1 means **not** selected, the reverse of the usual convention.

## Controls

| Item | Papers | of 18 |
|---|---|---|
| Encoding flipped, permuted or randomised; or a fitness-free test | 0 | 0% |
| Equal-budget random search as a baseline | 0 | 0% |
| GA or binary PSO among the baselines | 14 | 78% |
| All-features baseline | 6 | 33% |
| Filter baseline | 0 | 0% |
| Subset size reported per method | 16 | 89% |
| Statistical test on subset size | 0 | 0% |
| Statistical test on accuracy or fitness | 12 | 67% |

Two entries in `summary_counts.csv` differ from this table and I have overridden them here: S4 is coded `baseline_random_search = yes` for random subsets that are not equal-budget, and O8 is coded `test_on_size = yes` for a ranking row with no p-value.

Fitness: 13 of 18 use the weighted error-plus-size form; 7 state the weights 0.99 and 0.01, one states 0.99 and 0.001, and the rest do not give numbers.

## Claims about subset size, by Stage 1 class

| Class | Papers | Claims fewer | Does not | No claim |
|---|---|---|---|---|
| Origin-pull risk (biased towards small subsets in Stage 1) | 2 (O6, O14) | 2 | 0 | 0 |
| Dispersion risk (whale or Harris hawks, non-V transfer) | 2 (O2, O8) | 1 | 1 | 0 |
| Audited optimiser, encoding not covered or not stated | 3 (S1, S8, O7) | 3 | 0 | 0 |
| Audited clean (PSO) | 2 (O3, O15) | 2 | 0 | 0 |
| Unaudited optimiser | 9 | 6 | 1 | 2 |
| Total | 18 | 14 | 2 | 2 |

- Among the 14 claims, 12 credit the algorithm (exploration, exploitation, operators) and 2 credit nothing. None credits the encoding. O5 and O6 also mention that the fitness term rewards small subsets.
- The claim rate is high in every class, including PSO, so in this set the claim does not track the bias class.
- Half the coded papers use optimisers the atlas has not audited (butterfly, salp swarm, moth-flame, manta ray, waterwheel, Archimedes and others).
- For 3 papers on audited optimisers the class cannot be assigned because the bounds or the decode rule are missing. That is the reporting gap acting directly.

### The two origin-pull papers

- **O6** (MbGWO-SFS, 161 citations): grey wolf on [0,1], bit = 1 if sigmoid(10(x − 0.5)) ≥ 0.5, which is the same as x ≥ 0.5. This is the `thr01` configuration of Stage 1. The paper says the method finds "the least number" of features for most datasets and credits "high exploration and exploitation".
- **O14** (grey wolf + Harris hawks, 121 citations): [0,1], bit = 1 with probability sigmoid(10(x − 0.5)). It reports fewer features than binary GWO, PSO and GA on 13 datasets and credits the method's ability.

## A check prompted by the coding: the shifted sigmoid on [0,1]

Five coded papers (O3, O5, O6, O7, O14) use sigmoid(10(x − 0.5)), which Stage 1 did not cover: its S transfer was sigmoid(x) on [−6, 6], centred on the origin. I added the stochastic form on [0,1] as encoding `S01` and ran it on the fitness-free landscape (my implementations, N = 30, T = 100, 300 runs). Size shift in null SDs; dispersion ratio in brackets where it is far from 1:

| Optimiser | `S01`, D = 50 | `S01`, D = 100 | `thr01`, D = 100 | `S01` randomised, D = 100 |
|---|---|---|---|---|
| PSO | +0.02 | +0.02 | −0.09 | −0.01 |
| DE | +0.06 | −0.08 | −0.05 | +0.07 |
| Grey wolf | −1.20 | −1.71 | −2.10 | −0.11 |
| Whale | −1.18 (17) | −1.52 (37) | −1.04 (33) | −0.04 |
| Sine cosine | −3.88 | −5.28 | −5.23 | +0.08 |
| Harris hawks | −3.59 (12) | −6.43 (20) | −2.61 (22) | −0.11 |
| AOA | −3.85 | −5.45 | −5.63 | +0.01 |

- The shifted sigmoid on [0,1] keeps the bias towards small subsets for the same five optimisers. For Harris hawks it is more than twice as large as under the threshold.
- So the Stage 1 statement "S transfer removes the size bias of grey wolf, sine cosine and AOA" holds only for a sigmoid centred on the origin. `RESULTS_stage1.md` should say so.
- The randomised wrapper removes it in every row (smallest p for the mean 0.067, uncorrected).
- Because of this result I moved O14 into the origin-pull class after coding. This is a post hoc change to the class rule in the protocol.
- Not tested: the exact update rules of these papers (O7 builds its positions from binary steps), so this shows the encoding is risky, not that a given paper's result is an artefact.

## Limitations

- 18 papers, chosen by access. The 34 closed Soft Computing papers may differ.
- One coder, and that coder is an AI. Fields the sub-agents flagged as uncertain: `size_attribution` (often a generic sentence about the method), `size_claim` where the text is mixed (S2, S6, O15), and `representation` for sigmoid-with-fixed-cut-off (O5, O6 coded as threshold).
- S4 (intelligent water drops) does not fit the codebook: the subset size is preset by a parameter.
- The outside sample is the most-cited open-access papers with "binary" or "wrapper" in the title, which favours papers that propose a new binary variant.

## For the second coder

1. Read `stage3/CODING_PROTOCOL.md`.
2. Fill `stage3/second_coder_sheet.csv` (18 rows, one per paper, DOI given) without opening `coded_first_coder.csv` or `stage3/coded/`.
3. Run `python analyse_stage3.py agree`. It writes Cohen's kappa and percent agreement per field to `stage3/agreement.csv`.

To extend the sample, save PDFs of the closed papers into a folder in the project; they can then be coded the same way.

## Files

- `stage3/CODING_PROTOCOL.md`: protocol and codebook
- `stage3/frame_soft_computing.csv`, `stage3/frame_outside.csv`: sampling frames
- `stage3/coded/*.json`: one file per paper with quotes and the URL read
- `stage3/coded_first_coder.csv`, `summary_counts.csv`, `claim_by_class.csv`: assembled results
- `stage3/second_coder_sheet.csv`: blank sheet
- `analyse_stage3.py`, `run_stage3_shifted_sigmoid.py`, `results/stage3_shifted_sigmoid.csv`
- `sbias/core.py`: encoding `S01` added
