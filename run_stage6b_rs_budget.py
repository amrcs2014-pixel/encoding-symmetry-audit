"""Stage 6b: uniform random search with the budget that the Harris hawks family really uses.
HHO, BHHO-S1 and QBHHO-Q4 evaluate about 4,260 masks per run (extra candidates in the dive phases), the other
optimisers and the random search of Stages 2 and 6 evaluate 3,000. Here random search runs for T = 142
generations of 30 (4,260 evaluations). ADDED AFTER the Stage 5 and 6 results were seen, as a check on them.
Paired Wilcoxon on test macro-F1 by seed; Holm over all cells of one setting."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import sys; sys.argv = sys.argv[:1]
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from prepare_uci import NAMES
from sbias.stats import holm


def run(kind, d, s):
    if kind == "dt":
        import run_stage2_clf2 as m
        m.T = 142; r = m.one(d, "RS", "bits", "std", s)
    else:
        import run_stage2_ids as m
        r = m.one(("uci-" if kind == "uci" else "") + d, "RS", "bits", "std", s, 0.01, 142)
    r.update(dataset=d, kind=kind); return r


J = [(k, d, s) for k, D in (("knn", ["unsw", "ton", "cic"]), ("dt", ["unsw", "ton", "cic"]), ("uci", NAMES)) for d in D for s in range(30)]
R = pd.DataFrame(Parallel(n_jobs=-2)(delayed(run)(*j) for j in J)); R.to_csv("results/stage6b_rs4260_runs.csv", index=False)
print(R.groupby("kind").evals.agg(["min", "max"]))
src = {"knn": ["results/stage5_ids_runs.csv", "results/stage2_runs.csv"], "dt": ["results/stage5_ids_dt_runs.csv", "results/stage2_runs_dt.csv"], "uci": ["results/stage6_uci_runs.csv"]}
rows = []
for k, fs in src.items():
    for f in fs:
        x = pd.read_csv(f, dtype={"mask": str}); x = x[(x.w == .01) & (x["T"] == 100)] if "w" in x else x
        x = x[(x.gmode == "std") & x.algo.isin(["HHO", "BHHO-S1", "QBHHO-Q4"])]
        for (d, a), y in x.groupby(["dataset", "algo"]):
            y = y.set_index("seed"); r = R[(R.kind == k) & (R.dataset == d)].set_index("seed"); assert len(y) == len(r) == 30
            e = y.macro_f1 - r.macro_f1
            rows.append(dict(kind=k, dataset=d, algo=a, rs=r.macro_f1.mean(), gap=e.mean(), p=stats.wilcoxon(e).pvalue, fit_gap=(y.fitness - r.fitness).mean()))
G = pd.DataFrame(rows); G["p_holm"] = G.groupby("kind").p.transform(lambda p: holm(p.values)); G.to_csv("results/stage6b_rs4260_gaps.csv", index=False)
print(G.round(4).to_string())
