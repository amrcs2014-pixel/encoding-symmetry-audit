"""Analysis of run_stage8_review.py: paired Wilcoxon by seed, Holm over all cells of one part and metric."""
import os, numpy as np, pandas as pd
from scipy import stats
from sbias.stats import holm
rd = lambda f: pd.read_csv(f"results/{f}.csv", dtype={"mask": str})
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)


def gaps(x, y, by, metrics, tag):
    """mean(x - y) paired by seed within the groups `by`"""
    m = x.merge(y, on=by + ["seed"], suffixes=("", "_0")); out = []
    for k, g in m.groupby(by):
        o = dict(zip(by, k if isinstance(k, tuple) else (k,))); o["n"] = len(g); assert len(g) == 30, (k, len(g))
        for c in metrics:
            e = g[c] - g[c + "_0"]; o[c + "_gap"] = e.mean(); o["p_" + c] = stats.wilcoxon(e).pvalue if (e != 0).any() else 1.
        out.append(o)
    G = pd.DataFrame(out)
    for c in metrics: G["p_" + c] = holm(G["p_" + c].values)
    G.insert(0, "tag", tag); return G


def vs_rs(x, rs, metrics, tag):
    """every optimiser against random search, Holm over all optimiser x dataset cells"""
    y = pd.concat([rs.assign(algo=a) for a in x.algo.unique()]); return gaps(x, y, ["dataset", "algo"], metrics, tag)


IDS = ["unsw", "ton", "cic"]
if __name__ != "__main__": os.path.exists = lambda f: False      # imported for the functions only
if os.path.exists("results/stage8_cap_runs.csv"):
    c = rd("stage8_cap_runs"); u = pd.concat([rd("stage2_runs"), rd("stage5_ids_runs"), rd("stage6_uci_runs")]); H = ["HHO", "BHHO-S1", "QBHHO-Q4"]; res = []
    for part, sel in (("ids", c.dataset.isin(IDS)), ("uci", ~c.dataset.isin(IDS))):
        d = c[sel]; st = d[d.gmode == "std"]
        for g in ("flip", "rand"): res.append(gaps(d[d.gmode == g], st, ["dataset", "algo"], ["size", "macro_f1"], f"{part}:{g}-std"))
        res.append(vs_rs(st, u[u.algo == "RS"], ["macro_f1", "fitness"], f"{part}:std-RS"))
        res.append(gaps(st, u[u.algo.isin(H) & (u.gmode == "std")], ["dataset", "algo"], ["size", "macro_f1", "fitness"], f"{part}:cap-full"))
    R = pd.concat(res)
    R.to_csv("results/stage8_cap_gaps.csv", index=False)
    print(c.groupby([c.dataset.isin(IDS), "algo", "gmode"]).apply(lambda x: (100 * x["size"] / x.D).mean()).unstack().round(1))
    print(R[R.tag.str.startswith("ids")].round(4).to_string()); x = R[R.tag.str.startswith("uci")]
    print(x.groupby(["tag", "algo"]).agg(size=("size_gap", "mean"), f1=("macro_f1_gap", "mean"), nsize=("p_size", lambda p: (p < .05).sum()), nf1=("p_macro_f1", lambda p: (p < .05).sum())))
    print(x[(x.p_macro_f1 < .05)].round(4).to_string())
if os.path.exists("results/stage8_big_runs.csv") and len(rd("stage8_big_runs")) == 2790:      # complete
    b = rd("stage8_big_runs"); st = b[b.gmode == "std"]
    A = gaps(b[b.gmode == "flip"], st, ["dataset", "algo"], ["size", "macro_f1", "fitness"], "big:flip-std")
    B = vs_rs(st[st.algo != "RS"], st[st.algo == "RS"], ["macro_f1", "fitness"], "big:std-RS")
    G = pd.concat([A, B]); G.to_csv("results/stage8_big_gaps.csv", index=False); print(b.groupby(["dataset", "algo", "gmode"])[["size", "macro_f1", "full_f1"]].mean().unstack().round(3).to_string()); print(G.round(4).to_string())
if os.path.exists("results/stage8_rf.csv"):
    f = rd("stage8_rf"); out = []
    for src, fs in (("ids", ["stage2_runs", "stage5_ids_runs"]), ("uci", ["stage6_uci_runs"]), ("big", ["stage8_big_runs"])):
        if f[f.src == src].seed.nunique() < 30: continue
        d = pd.concat([rd(x) for x in fs]).merge(f[f.src == src].drop(columns="src"), on=["dataset", "seed", "mask"]); st = d[d.gmode == "std"]
        out.append(gaps(d[d.gmode == "flip"], st, ["dataset", "algo"], ["rf_f1"], src + ":flip-std"))
        out.append(vs_rs(st[~st.algo.str.startswith("RS")], st[st.algo == "RS"], ["rf_f1"], src + ":std-RS")); print(src, d.groupby("dataset")[["macro_f1", "rf_f1"]].mean().round(3).to_string())
    R = pd.concat(out); R.to_csv("results/stage8_rf_gaps.csv", index=False)
    print(R.groupby("tag").agg(cells=("n", "size"), sig=("p_rf_f1", lambda p: (p < .05).sum()))); print(R[R.p_rf_f1 < .05].round(4).to_string())
