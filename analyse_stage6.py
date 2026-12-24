"""Stage 6 analysis, fixed before the runs finished (2026-12-13). See run_stage6_uci.py."""
import numpy as np, pandas as pd
from scipy import stats
from sbias.stats import holm

df = pd.read_csv("results/stage6_uci_runs.csv", dtype={"mask": str})
df["frac"] = df["size"] / df["D"]
assert (df.groupby(["dataset", "algo", "gmode"]).seed.nunique() == 30).all(), "incomplete runs"
wil = lambda e: stats.wilcoxon(e).pvalue if np.any(np.abs(e) > 1e-12) else 1.0
M = ("frac", "macro_f1", "fitness", "worst_recall")

# (1) per dataset and optimiser
rows = []
for (d, a), x in df[df.algo != "RS"].groupby(["dataset", "algo"]):
    P = {c: x.pivot(index="seed", columns="gmode", values=c) for c in M}
    for o in ("flip", "rand"):
        r = dict(dataset=d, algo=a, versus=o, D=x.D.iloc[0])
        for c in M:
            e = P[c][o] - P[c]["std"]
            r.update({f"{c}_std": P[c]["std"].mean(), f"{c}_other": P[c][o].mean(), f"{c}_gap": e.mean(), f"p_{c}": wil(e)})
        rows.append(r)
G = pd.DataFrame(rows)
for c in M:
    G[f"p_{c}_holm"] = holm(G[f"p_{c}"].values)
G.to_csv("results/stage6_uci_gaps.csv", index=False)

# (2) across datasets: unit of analysis = dataset mean
rows = []
for (a, o), x in G.groupby(["algo", "versus"]):
    r = dict(algo=a, versus=o)
    for c in ("frac", "macro_f1"):
        e = x[f"{c}_gap"]
        s = x[f"p_{c}_holm"] < .05
        r.update({f"{c}_std": x[f"{c}_std"].mean(), f"{c}_other": x[f"{c}_other"].mean(), f"{c}_gap": e.mean(), f"{c}_min": e.min(), f"{c}_max": e.max(),
                  f"{c}_pos": int((e > 0).sum()), f"{c}_sig_pos": int((s & (e > 0)).sum()), f"{c}_sig_neg": int((s & (e < 0)).sum()), f"p_{c}": wil(e)})
    rows.append(r)
A = pd.DataFrame(rows)
for c in ("frac", "macro_f1"):
    A[f"p_{c}_holm"] = holm(A[f"p_{c}"].values)
A.to_csv("results/stage6_uci_across.csv", index=False)

# (3) standard encoding against equal-budget random search
S = df[df.gmode == "std"].groupby(["algo", "dataset"])[["frac", "macro_f1", "fitness"]].mean().unstack(0)
rows = []
for a in S["macro_f1"].columns.drop("RS"):
    e = S["macro_f1"][a] - S["macro_f1"]["RS"]
    ps = []
    for d, x in df[(df.gmode == "std") & df.algo.isin([a, "RS"])].groupby("dataset"):
        q = x.pivot(index="seed", columns="algo", values="macro_f1"); ps.append(wil(q[a] - q["RS"]))
    rows.append(dict(algo=a, macro_f1=S["macro_f1"][a].mean(), minus_RS=e.mean(), wins=int((e > 0).sum()), p=wil(e), ps=ps, e=e.values))
B = pd.DataFrame(rows); B["p_holm"] = holm(B.p.values)
H = holm(np.concatenate(B.ps.values)).reshape(len(B), -1)
B["sig_better"] = [(int(((h < .05) & (e > 0)).sum())) for h, e in zip(H, B.e)]; B["sig_worse"] = [(int(((h < .05) & (e < 0)).sum())) for h, e in zip(H, B.e)]
B = B.drop(columns=["ps", "e"]); B.to_csv("results/stage6_uci_vs_rs.csv", index=False)

# rank of each optimiser by subset size (1 = fewest) under the standard and the flipped encoding
K = df[df.algo != "RS"].groupby(["gmode", "dataset", "algo"]).frac.mean().unstack().rank(axis=1).groupby("gmode").mean().T
K.to_csv("results/stage6_uci_size_ranks.csv")
if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
    for t in (A.drop(columns=["p_frac", "p_macro_f1"]), B, K):
        print(t.round(4).to_string(), "\n")
