"""Stage 5b/c: named binary variants on (b) the known-optimum tasks of Stage 1b and (c) the
intrusion-detection grid of Stage 2 (5-NN, w = 0.01, same rows and seeds), standard / flipped /
shuffled / randomised. Paired Wilcoxon by run or seed, Holm over all cells of one metric.
The flip is relative to each paper's own polarity.

usage: python run_stage5_tasks_ids.py tasks|ids|clf2
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
WHAT = sys.argv[1] if len(sys.argv) > 1 else "tasks"
sys.argv = [sys.argv[0]]                                   # the imported Stage 2 script parses argv
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sbias.stats import holm

ALGOS = ["bGWO1", "bGWO2", "BHHO-S1", "QBHHO-Q4", "BAOA-S1", "BAOA-S1LF"]


def _register():
    from sbias import optimizers
    from sbias.variants import VARIANTS
    optimizers.ALL.update(VARIANTS); optimizers.BINARY.update(VARIANTS)


def task(a, D, k, g):
    _register()
    from sbias.runner import run_config
    r = run_config(a, "bits", D, 30, 100, 200, task="fs", gmode=g, k=k)
    return dict(algo=a, D=D, k=k, gmode=g, size=r["sizes"], exact=r["exact"].astype(float), regret=r["fits"])


def ids(d, a, g, s):
    _register()
    import run_stage2_ids as m
    return m.one(d, a, "bits", g, s, 0.01, 100)


def clf2(d, a, g, s):
    _register()
    import run_stage2_clf2 as m
    return m.one(d, a, "bits", g, s)


def gaps(df, key, unit, metrics):
    rows = []
    for k, x in df.groupby(key):
        P = {c: x.pivot(index=unit, columns="gmode", values=c) for c in metrics}
        for o in [g for g in ("flip", "shuf", "rand") if g in set(x.gmode)]:
            r = dict(zip(key, k), versus=o)
            for c in metrics:
                e = P[c][o] - P[c]["std"]
                r[f"{c}_std"], r[f"{c}_other"] = P[c]["std"].mean(), P[c][o].mean()
                r[f"{c}_gap"] = e.mean()
                r[f"p_{c}"] = stats.wilcoxon(e).pvalue if np.any(e != 0) else 1.0
            rows.append(r)
    G = pd.DataFrame(rows)
    for c in metrics:
        G[f"p_{c}_holm"] = holm(G[f"p_{c}"].values)
    return G


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
    if WHAT == "tasks":
        J = [(a, D, k, g) for a in ALGOS for D, k in ((40, 5), (40, 35), (100, 10), (100, 90)) for g in ("std", "flip", "rand")]
        R = Parallel(n_jobs=-2)(delayed(task)(*j) for j in J)
        df = pd.concat([pd.DataFrame(r).assign(run=range(200)) for r in R])
        df.to_csv("results/stage5_tasks_runs.csv", index=False)
        print(df.pivot_table(index=["algo", "gmode"], columns=["D", "k"], values=["exact", "size", "regret"]).round(4).to_string())
        G = gaps(df, ["algo", "D", "k"], "run", ["size", "regret"]); G.to_csv("results/stage5_tasks_gaps.csv", index=False)
    else:
        fn, suf = (ids, "ids") if WHAT == "ids" else (clf2, "ids_dt")
        J = [(d, a, g, s) for d in ("unsw", "ton", "cic") for a in ALGOS for g in ("std", "flip", "shuf", "rand") for s in range(30)]
        out = f"results/stage5_{suf}_runs.csv"                # saved after every block; a rerun resumes
        old = pd.read_csv(out, dtype={"mask": str}) if os.path.exists(out) else pd.DataFrame()
        done = set(zip(old.dataset, old.algo, old.gmode, old.seed)) if len(old) else set()
        J = [j for j in J if j not in done]
        print(f"{len(done)} done, {len(J)} to run", flush=True)
        with Parallel(n_jobs=-2) as pool:
            for i in range(0, len(J), 110):
                old = pd.concat([old, pd.DataFrame(pool(delayed(fn)(*j) for j in J[i:i + 110]))])
                old.to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out)
                print(f"{len(old)} saved", flush=True)
        df = old
        G = gaps(df, ["dataset", "algo"], "seed", ["size", "fitness", "macro_f1", "worst_recall"]); G.to_csv(f"results/stage5_{suf}_gaps.csv", index=False)
    print(G.round(4).to_string(index=False))
