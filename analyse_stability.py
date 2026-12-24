"""Cost of the randomised wrapper for a single run: run-to-run spread and stability of the returned subset, from the
stored masks (30 seeds). Stability: Nogueira, Sechidis and Brown (2018); 1 = same subset always, 0 = chance.
Every seed also draws new rows, so the values mix optimiser and data variability; encodings are compared at equal data."""
import numpy as np, pandas as pd
from scipy import stats
from sbias.stats import holm


def nogueira(Z):
    M, d = Z.shape; p = Z.mean(0); k = p.sum() / d
    return np.nan if k in (0, 1) else 1 - (M / (M - 1) * p * (1 - p)).mean() / (k * (1 - k))


F = {"ids": ["stage2_runs", "stage5_ids_runs"], "uci": ["stage6_uci_runs"], "sym": ["stage4_symbox_ids_runs"]}
rows = []
for src, fs in F.items():
    d = pd.concat([pd.read_csv(f"results/{f}.csv", dtype={"mask": str}) for f in fs]); d = d[d.gmode.isin(["std", "flip", "rand"])]
    for (n, a, g), x in d.groupby(["dataset", "algo", "gmode"]):
        Z = np.array([[int(c) for c in m] for m in x["mask"]]); assert len(Z) == 30
        rows.append(dict(src=src, dataset=n, algo=a, gmode=g, stab=nogueira(Z), size_sd=100 * x["size"].std() / x.D.iloc[0], f1_sd=x.macro_f1.std(), f1=x.macro_f1.mean(), fit=x.fitness.mean()))
T = pd.DataFrame(rows); T.to_csv("results/stability.csv", index=False)
pd.set_option("display.width", 220)
for s in F: print(s); print(T[T.src == s].pivot_table(index="algo", columns="gmode", values=["stab", "size_sd", "f1_sd"]).round(3).to_string())
out = []
for s in ("uci", "ids"):
    for a, x in T[T.src == s].groupby("algo"):
        y = x.pivot(index="dataset", columns="gmode")
        if "rand" not in y["stab"]: continue
        for c in ("stab", "size_sd", "f1_sd", "fit"):
            e = y[c]["rand"] - y[c]["std"]; out.append(dict(src=s, algo=a, metric=c, gap=e.mean(), p=stats.wilcoxon(e).pvalue))
O = pd.DataFrame(out); O["p_holm"] = O.groupby(["src", "metric"]).p.transform(lambda p: holm(p.values)); O.to_csv("results/stability_gaps.csv", index=False)
print(O[O.src == "uci"].round(4).to_string())
