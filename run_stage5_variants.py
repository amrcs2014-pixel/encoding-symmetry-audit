"""Stage 5a: named binary variants of the literature on the fitness-free landscape.
N=30, T=100, R=500, D=50 and 100, standard and randomised encoding; Holm over all cells of one mode."""
import pandas as pd
from joblib import Parallel, delayed
from sbias import optimizers
from sbias.variants import VARIANTS, NAMED
from sbias.stats import f0_metrics, holm


def one(a, D, g, N=30, T=100, R=500):
    optimizers.ALL.update(VARIANTS); optimizers.BINARY.update(VARIANTS)
    from sbias.runner import run_config
    r = run_config(a, "bits", D, N, T, R, gmode=g)
    m = f0_metrics(r["sizes"], r["freq"], D)
    return dict(algo=a, named=a in NAMED, D=D, N=N, T=T, R=R, gmode=g, mean_size=m["mean_size"], shift_null_sd=m["shift_null_sd"],
                var_ratio=m["var_ratio"], p_mean=m["p_mean"], p_disp=m["p_disp"], evals=r["evals"].mean(),
                mean_size_evaluated=r["eval_size"].mean())


if __name__ == "__main__":
    jobs = [(a, D, g) for a in VARIANTS for D in (50, 100) for g in ("std", "rand")]
    jobs += [(a, D, "std", 10) for a in ("bGWO1", "bGWO2", "QBHHO-Q4", "BHHO-S1") for D in (50, 100)]
    df = pd.DataFrame(Parallel(n_jobs=-2)(delayed(one)(*j) for j in jobs))
    for c in ("p_mean", "p_disp"):
        df[c + "_holm"] = df.groupby("gmode")[c].transform(lambda p: holm(p.values))
    df["material"] = (df.shift_null_sd.abs() > 1) | (df.var_ratio > 2) | (df.var_ratio < 0.5)
    df.to_csv("results/stage5_f0.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(df.drop(columns=["named", "T", "R", "p_mean", "p_disp"]).round(3).to_string(index=False))
