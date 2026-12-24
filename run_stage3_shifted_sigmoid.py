"""Stage 3 follow-up: the encoding several coded papers use, bit ~ Bernoulli(sigmoid(10(x - 0.5))) on [0,1],
is not in the Stage 1 atlas. Audit it on the fitness-free landscape (native optimisers, N=30, T=100, R=300)."""
import pandas as pd
from joblib import Parallel, delayed
from sbias.runner import run_config
from sbias.stats import f0_metrics
from sbias.optimizers import CONTINUOUS


def one(a, e, D, g):
    r = run_config(a, e, D, 30, 100, 300, gmode=g)
    m = f0_metrics(r["sizes"], r["freq"], D)
    return dict(algo=a, enc=e, D=D, gmode=g, mean_size=m["mean_size"], shift_null_sd=m["shift_null_sd"],
                p_mean=m["p_mean"], var_ratio=r["sizes"].var(ddof=1) / (D / 4))


if __name__ == "__main__":
    jobs = [(a, e, D, g) for a in CONTINUOUS for D in (50, 100) for e, g in (("S01", "std"), ("S01", "rand"), ("thr01", "std"))]
    df = pd.DataFrame(Parallel(n_jobs=-2)(delayed(one)(*j) for j in jobs))
    df.to_csv("results/stage3_shifted_sigmoid.csv", index=False)
    print(df.round(3).to_string(index=False))
