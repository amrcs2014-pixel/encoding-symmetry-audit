"""Stage 6c: sparse random search (inclusion probability 0.25 and 0.125) on the 13 UCI datasets, as in Stage 2.
ADDED AFTER the Stage 6 results were seen, to test the reading "a pull towards few features is a sparsity prior".
Paired Wilcoxon on test macro-F1; Holm over the 26 cells against uniform random search, and over the cells
optimiser x dataset against the better-motivated single control RS-p12."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import sys; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from prepare_uci import NAMES
from sbias.stats import holm


def run(d, a, s):
    import run_stage2_ids as m
    r = m.one("uci-" + d, a, "bits", "std", s, 0.01, 100); r["dataset"] = d; return r


F = "results/stage6c_sparse_runs.csv"
if not os.path.exists(F):
    pd.DataFrame(Parallel(n_jobs=-2)(delayed(run)(d, a, s) for d in NAMES for a in ("RS-p25", "RS-p12") for s in range(30))).to_csv(F, index=False)
S = pd.read_csv(F, dtype={"mask": str}); M = pd.read_csv("results/stage6_uci_runs.csv", dtype={"mask": str})
wil = lambda e: stats.wilcoxon(e).pvalue if np.any(np.abs(e) > 1e-12) else 1.0
c = lambda d, x, a, g="std": x[(x.dataset == d) & (x.algo == a) & (x.gmode == g)].set_index("seed").sort_index()
rows = [dict(dataset=d, algo=a, size=c(d, S, a)["size"].mean(), D=int(S[S.dataset == d].D.iloc[0]), f1=c(d, S, a).macro_f1.mean(), rs=c(d, M, "RS").macro_f1.mean(),
             gap=(e := c(d, S, a).macro_f1 - c(d, M, "RS").macro_f1).mean(), p=wil(e)) for d in NAMES for a in ("RS-p25", "RS-p12")]
A = pd.DataFrame(rows); A["p_holm"] = holm(A.p.values); A.to_csv("results/stage6c_sparse_vs_rs.csv", index=False); print(A.round(4).to_string())
pulled = ["GWO", "SCA", "AOA", "QBHHO-Q4", "bGWO2"]
for ref, lab in (("RS", "flipped pulled optimisers against uniform random search"), ("RS-p12", "standard pulled optimisers against sparse random search 0.125"), ("RS-p25", "same, 0.25")):
    rows = []
    for a in pulled:
        for d in NAMES:
            e = c(d, M, a, "flip" if ref == "RS" else "std").macro_f1 - c(d, M if ref == "RS" else S, ref).macro_f1
            rows.append(dict(algo=a, dataset=d, gap=e.mean(), p=wil(e)))
    B = pd.DataFrame(rows); B["p_holm"] = holm(B.p.values); print(lab); print(B.pivot(index="algo", columns="dataset", values="gap").round(3).to_string())
    print("significant:", B[B.p_holm < .05].round(4).to_string())
    B.to_csv(f"results/stage6c_pulled_vs_{ref}.csv", index=False)
