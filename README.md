# Encoding-symmetry audit of subset-size bias

Code and results for "Is it the optimiser or the encoding? An encoding-symmetry audit of subset-size bias in metaheuristic feature selection".

## Audit your own optimiser

`encoding_audit.py` is a single file (numpy, scipy). `audit_fitness_free` gives the size shift and the dispersion ratio, `flip_test` the paired gap under a flipped encoding, and `RandomisedEncoding` is the wrapper. Examples are in `examples/`; the 21-item checklist is `REPORTING_CHECKLIST.md`.

## Install and test

Python 3.11. `pip install -r requirements.txt`, then `python -m pytest tests` (30 tests, about a minute).

## What produces what

| Paper | Script | Output in `results/` |
|---|---|---|
| Section 4, atlas and replication | `run_stage1_atlas.py`, `run_stage1_replicate.py` | `stage1_atlas*.csv`, `stage1_replication.csv` |
| Section 4.4, mechanisms | `run_stage1c_ablations.py`, `run_stage7b_hho.py` | `stage1c_ablations.csv`, `stage7b_hho.csv` |
| Section 4.5, shifted sigmoid | `run_stage3_shifted_sigmoid.py` | `stage3_shifted_sigmoid.csv` |
| Sections 4.7, 4.8 and 9.1 (fitness-free part) | `run_stage7_review.py` | `stage7_review.csv` |
| Section 5, known optimum | `run_stage1b_flip.py` | `stage1b_*.csv` |
| Section 6, intrusion detection | `prepare_stage2_data.py`, `run_stage2_ids.py`, `run_stage2_clf2.py`, `analyse_stage2.py` | `stage2_*.csv` |
| Section 7, published variants | `run_stage5_variants.py`, `run_stage5_tasks_ids.py`, `compare_published_sizes.py` | `stage5_*.csv` |
| Section 8, UCI | `prepare_uci.py`, `run_stage6_uci.py`, `run_stage6b_rs_budget.py`, `run_stage6c_sparse_rs.py`, `analyse_stage6.py` | `stage6*.csv` |
| Section 9, robustness checks | `run_stage8_review.py cap\|bigprep\|big\|bigsparse\|rf`, `analyse_stage8.py`, `analyse_stage8b.py` | `stage8*.csv` |
| Section 10, remedies | `run_stage4_repair.py`, `analyse_stability.py` | `stage4_*.csv`, `stability*.csv` |
| Figures | `paper/make_figures_q1.py` (run from this folder) | `paper/fig*.pdf` |
| Supplement S2 | `stage3/`, `analyse_stage3.py` | `stage3/*.csv` |

Data sources and checksums: `data/PROVENANCE.md`.

## Known points

- The 5-NN test scores were corrected on 2026-12-16 (`sbias/knn.py`, `rescore.py`, `reanalyse_after_rescore.py`). `results/reanalysis_compare.txt` lists old and new values. Logs written before that date show the old scores. The searches were not affected.
- A rerun of the differential-evolution rows of the atlas does not match the stored files bit for bit, because NumPy was reinstalled after they were made; the distributions agree. Versions are now pinned.
- The code was written with an AI assistant; the tests are automated.
