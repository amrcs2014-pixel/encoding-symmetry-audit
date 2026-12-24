"""Stage 2 analysis: summaries, encoding gaps (paired by seed, Wilcoxon + Holm), baselines, stability.

usage: python analyse_stage2.py [suffix]     suffix: '' (main), '_sweep', '_mealpy', ...
"""
import sys, itertools
import numpy as np, pandas as pd
from scipy import stats
from sbias.stats import holm

SUF = sys.argv[1] if len(sys.argv) > 1 else ""
METRICS = ("size", "fitness", "macro_f1", "worst_recall")


def jaccard(masks):
    A = np.array([[int(c) for c in m] for m in masks], dtype=bool)
    v = [(a & b).sum() / max(1, (a | b).sum()) for a, b in itertools.combinations(A, 2)]
    return float(np.mean(v))


def wil(d):
    return stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0


def main():
    df = pd.read_csv(f"results/stage2_runs{SUF}.csv", dtype={"mask": str})
    key = ["dataset", "w", "T", "algo", "gmode"]
    g = df.groupby(key)
    summ = g.agg(D=("D", "first"), size=("size", "mean"), size_sd=("size", "std"), fitness=("fitness", "mean"),
                 val_err=("val_err", "mean"), macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                 worst_recall=("worst_recall", "mean"), mi_f1=("mi_f1", "mean"), rand_f1=("rand_f1", "mean"),
                 full_f1=("full_f1", "mean"), evals=("evals", "mean")).reset_index()
    summ["jaccard"] = [jaccard(d["mask"].values) for _, d in g]
    summ["size_shift_null_sd"] = (summ["size"] - summ.D / 2) / (np.sqrt(summ.D) / 2)
    summ.to_csv(f"results/stage2_summary{SUF}.csv", index=False)

    gaps, base = [], []
    for (ds, w, T, a), d in df.groupby(["dataset", "w", "T", "algo"]):
        s = d[d.gmode == "std"].set_index("seed").sort_index()
        for other in ("flip", "shuf", "rand"):
            o = d[d.gmode == other].set_index("seed").sort_index()
            if o.empty:
                continue
            row = dict(dataset=ds, w=w, T=T, algo=a, versus=other)
            for c in METRICS:
                diff = (o[c] - s[c]).values
                row[c + "_std"], row[c + "_other"], row[c + "_gap"] = s[c].mean(), o[c].mean(), diff.mean()
                row[c + "_noise_sd"] = s[c].std()                      # seed-to-seed sd under the standard encoding
                row["p_" + c] = wil(diff)
            gaps.append(row)
        # baselines, for the standard encoding, paired by seed
        row = dict(dataset=ds, w=w, T=T, algo=a, size=s["size"].mean(), macro_f1=s.macro_f1.mean())
        for b in ("mi_f1", "rand_f1", "full_f1"):
            diff = (s.macro_f1 - s[b]).values
            row["minus_" + b], row["p_" + b] = diff.mean(), wil(diff)
        for rs in ("RS", "RS-p25", "RS-p12"):
            r = df[(df.dataset == ds) & (df.w == w) & (df["T"] == T) & (df.algo == rs)].set_index("seed").sort_index()
            if r.empty or a == rs:
                continue
            for c in ("fitness", "macro_f1"):
                diff = (s[c] - r[c]).values
                row[f"{c}_minus_{rs}"], row[f"p_{c}_{rs}"] = diff.mean(), wil(diff)
        base.append(row)
    gp = pd.DataFrame(gaps)
    for c in METRICS:
        gp[f"p_{c}_holm"] = holm(gp["p_" + c].values)
    gp.to_csv(f"results/stage2_gaps{SUF}.csv", index=False)
    bs = pd.DataFrame(base)
    for c in [c for c in bs.columns if c.startswith("p_")]:
        ok = bs[c].notna()
        bs.loc[ok, c + "_holm"] = holm(bs.loc[ok, c].values)
    bs.to_csv(f"results/stage2_baselines{SUF}.csv", index=False)

    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 600); pd.set_option("display.max_columns", 60)
    idx = ["dataset", "w", "T", "algo"]
    for c in ("size", "macro_f1", "worst_recall", "fitness", "jaccard"):
        print("\n==", c); print(summ.pivot_table(index=idx, columns="gmode", values=c).round(3))
    print("\n== gaps"); print(gp[["dataset", "w", "T", "algo", "versus", "size_gap", "p_size_holm", "fitness_gap", "p_fitness_holm",
                                 "macro_f1_gap", "macro_f1_noise_sd", "p_macro_f1_holm", "worst_recall_gap", "p_worst_recall_holm"]].round(4))
    print("\n== baselines (standard encoding)"); print(bs.round(4))


if __name__ == "__main__":
    main()
