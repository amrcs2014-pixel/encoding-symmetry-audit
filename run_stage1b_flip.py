"""Stage 1b: flip gap and randomised encoding on synthetic objectives with a known optimum.

Sparse tasks: k relevant features of D with k small (optimum is a small subset).
Dense tasks:  k close to D (optimum is a large subset) - the case where a hidden pull toward
              small subsets should turn from a help into a handicap.
Each configuration runs under the standard encoding, the flipped encoding (1 means "drop") and the
randomised encoding (random permutation and random flip mask drawn once per run).
"""
import sys, time
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sbias.runner import run_config
from sbias.stats import holm
from sbias.optimizers import CONTINUOUS

TASKS = [(40, 5), (40, 35), (100, 10), (100, 90)]
N, T, R = 30, 100, 200
BACKEND = sys.argv[1] if len(sys.argv) > 1 else "native"      # 'native' or 'mealpy'
R = int(sys.argv[2]) if len(sys.argv) > 2 else R
SUF = "" if BACKEND == "native" else "_" + BACKEND


def main():
    t0 = time.time()
    G = []
    for D, k in TASKS:
        for g in ("std", "flip", "rand"):
            G += [(a, e, D, k, g) for a in CONTINUOUS for e in ("thr01", "S")]
            if BACKEND == "native":                          # binary controls exist only natively
                G += [(a, "bits", D, k, g) for a in ("GA", "BPSO")]
        if BACKEND == "native":
            G += [(a, "bits", D, k, "std") for a in ("RS", "RS-p25", "RS-p12", "RS-p75", "RS-p88")]
    res = Parallel(n_jobs=-2, verbose=1)(
        delayed(run_config)(a, e, D, N, T, R, task="fs", gmode=g, k=k, backend=BACKEND) for (a, e, D, k, g) in G)
    by = {(r["algo"], r["enc"], r["D"], r["k"], r["gmode"]): r for r in res}
    rows = []
    for (a, e, D, k, g), r in by.items():
        rows.append(dict(algo=a, enc=e, D=D, k=k, task="sparse" if k < D / 2 else "dense", gmode=g,
                         mean_size=r["sizes"].mean(), sd_size=r["sizes"].std(ddof=1),
                         share_all_relevant=r["hits"].mean(), share_exact_optimum=r["exact"].mean(),
                         mean_regret=r["fits"].mean(), mean_evals=r["evals"].mean()))
    df = pd.DataFrame(rows)
    df.to_csv(f"results/stage1b_tasks{SUF}.csv", index=False)

    gaps = []
    for (a, e, D, k, g), r in by.items():
        if g != "std" or (a, e, D, k, "flip") not in by:
            continue
        for other in ("flip", "rand"):
            o = by[(a, e, D, k, other)]
            d = o["fits"] - r["fits"]                       # paired by run: same task instance
            p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            gaps.append(dict(algo=a, enc=e, D=D, k=k, task="sparse" if k < D / 2 else "dense", versus=other,
                             size_std=r["sizes"].mean(), size_other=o["sizes"].mean(),
                             exact_std=r["exact"].mean(), exact_other=o["exact"].mean(),
                             regret_std=r["fits"].mean(), regret_other=o["fits"].mean(),
                             regret_gap=d.mean(), gap_in_sd=d.mean() / (d.std(ddof=1) + 1e-300), p=p))
    gp = pd.DataFrame(gaps)
    gp["p_holm"] = holm(gp.p.values)
    gp.to_csv(f"results/stage1b_gaps{SUF}.csv", index=False)
    print(f"{len(df)} configurations, {time.time()-t0:.0f} s")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(df.pivot_table(index=["algo", "enc", "gmode"], columns=["D", "k"], values="share_exact_optimum").round(2))
    print(df.pivot_table(index=["algo", "enc", "gmode"], columns=["D", "k"], values="mean_size").round(1))
    print(df.pivot_table(index=["algo", "enc", "gmode"], columns=["D", "k"], values="mean_regret").round(5))


if __name__ == "__main__":
    main()
