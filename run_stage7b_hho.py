"""Stage 7b: the residual asymmetry of Harris hawks on the symmetric box with 4,000 runs. The runs are strongly
over-dispersed, so the standard error comes from the runs (t test), not from the binomial null."""
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sbias.runner import run_config
G = [(a, D) for a in ("HHO", "HHO-exsign") for D in (20, 50, 100, 300)]
def part(a, D, b):
    import sbias.runner as r
    r.BASE_SEED = 20261216 + b
    return run_config(a, "thr_sym", D, 30, 100, 250)["sizes"]
R = Parallel(n_jobs=-2)(delayed(part)(a, D, b) for a, D in G for b in range(16)); rows = []
for i, (a, D) in enumerate(G):
    s = np.concatenate(R[16 * i:16 * i + 16]); x = (s - D / 2) / (np.sqrt(D) / 2)
    rows.append(dict(algo=a, D=D, runs=len(x), shift=x.mean(), se=x.std(ddof=1) / len(x) ** .5, p=stats.ttest_1samp(x, 0).pvalue, var_ratio=x.var(ddof=1)))
d = pd.DataFrame(rows); d.to_csv("results/stage7b_hho.csv", index=False); print(d.round(4).to_string())
