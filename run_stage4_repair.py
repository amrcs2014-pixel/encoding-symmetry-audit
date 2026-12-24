"""Stage 4: what the randomised-encoding wrapper costs and reveals, and a repair at the source.

A. Fitness-free landscape under the randomised encoding: does the returned size become Binomial(D, 1/2)?
B. Synthetic tasks with a known optimum under the symmetric box [-1, 1] with threshold 0 (thr_sym),
   standard / flipped / randomised: does moving the origin onto the threshold remove the gaps?
C. The same on the three intrusion-detection datasets (needs data/prepared from Stage 2).
D. Overhead of the wrapper per evaluation.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sbias.runner import run_config
from sbias.stats import f0_metrics

sys.argv = [sys.argv[0], "main", "native"]
import run_stage2_ids as s2

BIASED = ("GWO", "SCA", "AOA", "WOA", "HHO")


def part_a():
    G = [(a, "thr01", D, g) for a in ("PSO", "DE") + BIASED for D in (50, 100) for g in ("std", "rand")]
    G += [(a, "bits", D, g) for a in ("GA", "BPSO") for D in (50, 100) for g in ("std", "rand")]
    res = Parallel(n_jobs=-2)(delayed(run_config)(a, e, D, 30, 100, 500, task="f0", gmode=g) for a, e, D, g in G)
    rows = [dict(algo=r["algo"], D=r["D"], gmode=r["gmode"], **f0_metrics(r["sizes"], r["freq"], r["D"])) for r in res]
    df = pd.DataFrame(rows); df.to_csv("results/stage4_f0_randomised.csv", index=False)
    return df


def part_b():
    G = [(a, e, D, k, g) for a in BIASED for e in ("thr01", "thr_sym") for D, k in ((40, 5), (40, 35), (100, 10), (100, 90))
         for g in ("std", "flip", "rand")]
    res = Parallel(n_jobs=-2)(delayed(run_config)(a, e, D, 30, 100, 200, task="fs", gmode=g, k=k) for a, e, D, k, g in G)
    df = pd.DataFrame([dict(algo=r["algo"], enc=r["enc"], D=r["D"], k=r["k"], gmode=r["gmode"], size=r["sizes"].mean(),
                            exact=r["exact"].mean(), regret=r["fits"].mean()) for r in res])
    df.to_csv("results/stage4_symbox_tasks.csv", index=False)
    return df


def part_c():
    G = [(d, a, "thr_sym", g) for d in ("unsw", "ton", "cic") for a in BIASED for g in ("std", "flip", "rand")]
    rows = Parallel(n_jobs=-2)(delayed(s2.one)(d, a, e, g, s) for d, a, e, g in G for s in range(30))
    df = pd.DataFrame(rows); df.to_csv("results/stage4_symbox_ids_runs.csv", index=False)
    return df


def part_d():
    from encoding_audit import RandomisedEncoding
    out = []
    for D in (40, 300):
        M = np.random.default_rng(0).integers(0, 2, (30, D)).astype(np.uint8)
        f = lambda m: m.sum(axis=1) / D
        w = RandomisedEncoding(D, "randomised", seed=0).wrap(f)
        t = time.perf_counter(); [f(M) for _ in range(20000)]; a = time.perf_counter() - t
        t = time.perf_counter(); [w(M) for _ in range(20000)]; b = time.perf_counter() - t
        out.append(dict(D=D, microseconds_per_mask_plain=a / 20000 / 30 * 1e6, microseconds_per_mask_wrapped=b / 20000 / 30 * 1e6))
    df = pd.DataFrame(out); df.to_csv("results/stage4_overhead.csv", index=False)
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    t0 = time.time()
    d = part_d(); print(d.round(3))
    a = part_a(); print(a[["algo", "D", "gmode", "mean_size", "shift_null_sd", "p_mean", "var_ratio", "p_disp"]].round(3).to_string())
    b = part_b(); print(b.pivot_table(index=["algo", "enc", "gmode"], columns=["D", "k"], values=["size", "exact"]).round(2).to_string())
    c = part_c(); print(c.pivot_table(index=["dataset", "algo"], columns="gmode", values=["size", "macro_f1", "fitness"]).round(3).to_string())
    print(f"{time.time()-t0:.0f} s")
