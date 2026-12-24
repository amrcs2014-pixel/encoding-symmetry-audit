"""Stage 1c: mechanism ablations on the fitness-free landscape (native implementations).

A. Greedy step      SCA, GWO, WOA with and without "keep the parent unless the child is better".
B. Shared scalars   WOA and HHO with their random coefficients drawn per dimension instead of
                    once per individual.
C. Tie rule         AOA with mu = 0.5 (MEALPY default) and 0.499 (paper) on the symmetric box,
                    decoded with x > 0 and with x >= 0.
Baseline rows are recomputed here, so the file stands alone; they must equal the atlas rows.
"""
import time
import pandas as pd
from joblib import Parallel, delayed
from sbias.runner import run_config
from sbias.stats import f0_metrics, holm

N, T, R = 30, 100, 500
DS = (20, 50, 100, 300)


def main():
    t0 = time.time()
    G = []
    for D in DS:
        G += [("A greedy", a, e, D) for a in ("SCA", "SCA-greedy", "GWO", "GWO-greedy") for e in ("thr01", "thr_neg")]
        G += [("A greedy", a, e, D) for a in ("WOA", "WOA-greedy") for e in ("thr01", "S")]
        G += [("B per-dim", a, e, D) for a in ("WOA", "WOA-pdAC", "WOA-pd", "WOA-pd-greedy", "HHO", "HHO-pd")
              for e in ("thr01", "thr_sym", "S")]
        G += [("C tie", a, e, D) for a in ("AOA", "AOA-mu50") for e in ("thr_sym", "thr_sym_ge", "thr01", "S")]
    uniq = sorted({g[1:] for g in G})
    res = Parallel(n_jobs=-2, verbose=1)(delayed(run_config)(a, e, D, N, T, R) for (a, e, D) in uniq)
    met = {u: f0_metrics(r["sizes"], r["freq"], r["D"]) for u, r in zip(uniq, res)}
    df = pd.DataFrame([dict(ablation=b, algo=a, enc=e, D=D, **met[(a, e, D)]) for (b, a, e, D) in G])
    for c in ("p_mean", "p_disp"):
        df[c + "_holm"] = holm(df[c].values)
    df.to_csv("results/stage1c_ablations.csv", index=False)
    print(f"{len(uniq)} configurations, {time.time()-t0:.0f} s")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    for v in ("shift_null_sd", "var_ratio", "mean_size"):
        print(v); print(df.pivot_table(index=["ablation", "algo", "enc"], columns="D", values=v).round(2).to_string())


if __name__ == "__main__":
    main()
