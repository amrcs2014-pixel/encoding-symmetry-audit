"""Stage 1: bias atlas on the fitness-free landscape.

  python run_stage1_atlas.py                 # native implementations
  python run_stage1_atlas.py --backend mealpy   # MEALPY implementations (needs: pip install mealpy)
"""
import argparse, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sbias.runner import run_config
from sbias.stats import f0_metrics, holm
from sbias.optimizers import CONTINUOUS

BITS = ["RS", "GA", "GA-1pt", "BPSO"]
ENCS = ["thr01", "thr_neg", "thr_sym", "S", "V"]


def grid(backend):
    g = []
    cont = list(CONTINUOUS)
    encs = [e for e in ENCS if not (backend == "mealpy" and e == "V")]
    native = backend == "native"
    R_main, R_sens = (500, 300) if native else (200, 100)   # MEALPY is ~50x slower per run
    for D in (20, 50, 100, 300):                         # main block
        if native:
            g += [("main", a, "bits", D, 30, 100, R_main) for a in BITS]
        g += [("main", a, e, D, 30, 100, R_main) for a in cont for e in encs]
    sens = ((30, 30), (30, 300), (30, 1000), (10, 100), (100, 100)) if native else ((30, 30), (30, 300))
    for N, T in sens:                                    # sensitivity, D = 100
        if native:
            g += [("sens", a, "bits", 100, N, T, R_sens) for a in BITS]
        g += [("sens", a, "thr01", 100, N, T, R_sens) for a in cont]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="native", choices=["native", "mealpy"])
    ap.add_argument("--jobs", type=int, default=-2)
    a = ap.parse_args()
    t0 = time.time()
    G = grid(a.backend)
    res = Parallel(n_jobs=a.jobs, verbose=1)(
        delayed(run_config)(algo, enc, D, N, T, R, backend=a.backend) for (_, algo, enc, D, N, T, R) in G)
    rows, raw = [], {}
    for (block, *_), r in zip(G, res):
        m = f0_metrics(r["sizes"], r["freq"], r["D"])
        rows.append(dict(block=block, algo=r["algo"], enc=r["enc"], D=r["D"], N=r["N"], T=r["T"], R=r["R"],
                         mean_evals=r["evals"].mean(), mean_size_all_evaluated=r["eval_size"].mean(), **m))
        raw[f"{block}|{r['algo']}|{r['enc']}|{r['D']}|{r['N']}|{r['T']}"] = r["sizes"]
    df = pd.DataFrame(rows)
    for c in ("p_mean", "p_disp", "p_position", "p_trend"):
        df[c + "_holm"] = holm(df[c].values)
    df["size_bias"] = df.p_mean_holm < 0.05
    df["dispersion_bias"] = df.p_disp_holm < 0.05
    df["material"] = (df.shift_null_sd.abs() > 1) | (df.var_ratio > 2) | (df.var_ratio < 0.5)
    tag = "" if a.backend == "native" else "_mealpy"
    df.to_csv(f"results/stage1_atlas{tag}.csv", index=False)
    np.savez_compressed(f"results/stage1_atlas{tag}_sizes.npz", **raw)
    print(f"{len(df)} configurations, {time.time()-t0:.0f} s")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(df[df.block == "main"].pivot_table(index=["algo", "enc"], columns="D", values="shift_null_sd").round(2))
    print(df[df.block == "main"].pivot_table(index=["algo", "enc"], columns="D", values="var_ratio").round(2))


if __name__ == "__main__":
    main()
