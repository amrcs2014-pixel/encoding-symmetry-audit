"""Stage 7a: checks added after an external pre-review (all marked as additions in the paper). Fitness-free landscape
and synthetic tasks, native code, N = 30, T = 100, 500 runs unless noted.
  A sdis     boundary rule: clip (main study), reflect, random re-initialisation, torus
  B vrule    V rule on the step, |tanh(x - x_parent)|, against the V rule on the position, |tanh(x)|
  C hhosign  Harris hawks with a random sign in the first exploration rule
  D cap      Harris hawks family under a hard cap of 3,000 evaluations (T = 71)
  E unique   share of distinct masks among the evaluated ones, all optimisers
"""
import os, pickle, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sbias import optimizers
from sbias.variants import VARIANTS, NAMED
from sbias.stats import f0_metrics, holm
from sbias.core import SDIS
C7 = ["PSO", "DE", "GWO", "WOA", "SCA", "HHO", "AOA"]


def one(block, a, e, D, T=100, task="f0", k=None, g="std", sdis="clip", cap=None, R=500, backend="native"):
    optimizers.ALL.update(VARIANTS); optimizers.BINARY.update(VARIANTS)
    from sbias.runner import run_config
    r = run_config(a, e, D, 30, T, R, task=task, k=k, gmode=g, sdis=sdis, max_fe=cap, track=True, backend=backend)
    o = dict(block=block, algo=a, enc=e, D=D, T=T, task=task, k=k, gmode=g, sdis=sdis, cap=cap, R=R, evals=r["evals"].mean(),
             unique=r["uniq"].mean(), oob_low=r["oob"][0], oob_high=r["oob"][1], exact=r["exact"].mean(), regret=r["fits"].mean())
    o.update(f0_metrics(r["sizes"], r["freq"], D))
    if r["flips"] is not None:
        f = r["flips"]; o.update(flip_first=f[0], flip_mid=f[len(f) // 2], flip_last=f[-10:].mean())
    return o


if __name__ == "__main__":
    t0 = time.time()
    G = [("sdis", a, e, D, 100, "f0", None, "std", s) for a in C7 + ["SCA-greedy", "GWO-greedy"] for e in ("thr01", "thr_neg", "thr_sym") for D in (50, 100) for s in SDIS]
    G += [("vrule", a, e, D) for a in C7 for e in ("V", "Vabs") for D in (20, 50, 100, 300)]
    G += [("vtask", a, e, 40, 100, "fs", k, g, "clip", None, 200) for a in C7 for e in ("V", "Vabs") for k in (5, 35) for g in ("std", "flip")]
    G += [("hhosign", a, e, D) for a in ("HHO", "HHO-exsign") for e in ("thr01", "thr_sym") for D in (20, 50, 100, 300)]
    G += [("cap", a, "thr01" if a == "HHO" else "bits", D, 71, "f0", None, "std", "clip", 3000) for a in ["HHO"] + [x for x in NAMED if "HHO" in x] for D in (50, 100)]
    G += [("cap", "HHO", "thr01", D, 71, "f0", None, "std", "clip", 3000) for D in (20, 300)]
    G += [("unique", a, "thr01" if a in C7 else "bits", D) for a in C7 + ["RS", "GA", "BPSO"] + list(NAMED) for D in (40, 100)]
    print(len(G), "configurations", flush=True)
    tmp = "results/stage7_partial.pkl"; done = pickle.load(open(tmp, "rb")) if os.path.exists(tmp) else {}
    todo = [g for g in G if g not in done]
    with Parallel(n_jobs=-2) as pool:
        for i in range(0, len(todo), 33):
            b = todo[i:i + 33]; done.update(zip(b, pool(delayed(one)(*g) for g in b))); pickle.dump(done, open(tmp, "wb")); print(len(done), f"{time.time()-t0:.0f} s", flush=True)
    df = pd.DataFrame([done[g] for g in G])
    f0 = df.task == "f0"
    for c in ("p_mean", "p_disp"):
        df.loc[f0, c + "_holm"] = df[f0].groupby("block")[c].transform(lambda p: holm(p.values))
    df["material"] = (df.shift_null_sd.abs() > 1) | (df.var_ratio > 2) | (df.var_ratio < .5)
    df.to_csv("results/stage7_review.csv", index=False); print(f"{time.time()-t0:.0f} s")
