"""Section 9.2, post hoc part: the larger samples against the main study, and the flipped encoding against random search."""
import numpy as np, pandas as pd
from scipy import stats
from sbias.stats import holm
from analyse_stage8 import rd, gaps, vs_rs
G = pd.read_csv("results/stage8_big_gaps.csv"); F = G[G.tag == "big:flip-std"]; R = G[G.tag == "big:std-RS"]
m = pd.concat([rd("stage2_runs"), rd("stage5_ids_runs")])
if "w" in m: m = m[m.w.isna() | (m.w == .01)]
if "T" in m: m = m[m["T"].isna() | (m["T"].isin([71, 100]))]
A = F.algo.unique(); m = m[m.algo.isin(list(A) + ["RS"])]; print("main-study runs per cell", m.groupby(["dataset", "algo", "gmode"]).seed.agg(["size", "nunique"]).agg(["min", "max"]).to_string())
st = m[m.gmode == "std"]; s0 = gaps(m[m.gmode == "flip"], st, ["dataset", "algo"], ["size", "macro_f1"], "small:flip-std"); r0 = vs_rs(st[st.algo != "RS"], st[st.algo == "RS"], ["macro_f1", "fitness"], "small:std-RS")
for x, y, c in ((F, s0, "size_gap"), (F, s0, "macro_f1_gap"), (R, r0, "macro_f1_gap")):
    z = x.merge(y, on=["dataset", "algo"], suffixes=("", "_small")); print(x.tag.iloc[0], c, "spearman", round(stats.spearmanr(z[c], z[c + "_small"])[0], 3), "same sign", (z[c] * z[c + "_small"] > 0).sum(), "of", len(z), "mean", round(z[c].mean(), 4), round(z[c + "_small"].mean(), 4))
print("size sig", (F.p_size < .05).sum(), F[F.p_size < .05].groupby("algo").size().to_dict()); print("f1 flip sig", (F.p_macro_f1 < .05).sum(), "small", (s0.p_macro_f1 < .05).sum()); print("vs RS better", ((R.p_macro_f1 < .05) & (R.macro_f1_gap > 0)).sum(), "worse", ((R.p_macro_f1 < .05) & (R.macro_f1_gap < 0)).sum(), "small better", ((r0.p_macro_f1 < .05) & (r0.macro_f1_gap > 0)).sum(), "worse", ((r0.p_macro_f1 < .05) & (r0.macro_f1_gap < 0)).sum())
b = rd("stage8_big_runs"); fl = vs_rs(b[b.gmode == "flip"], b[b.algo == "RS"], ["macro_f1", "fitness"], "big:flip-RS")
z = R.merge(r0, on=["dataset", "algo"], suffixes=("", "_small")).merge(fl, on=["dataset", "algo"], suffixes=("", "_flip")); pd.concat([s0, r0, fl]).to_csv("results/stage8b_gaps.csv", index=False)
print(z[["dataset", "algo", "macro_f1_gap_small", "p_macro_f1_small", "macro_f1_gap", "p_macro_f1", "macro_f1_gap_flip", "p_macro_f1_flip", "fitness_gap", "p_fitness"]].round(4).to_string())
# selected against all features, and validation-to-test agreement
print(b.groupby(["dataset"]).apply(lambda d: pd.Series(dict(full=d.full_f1.mean(), rs=d[d.algo == "RS"].macro_f1.mean(), all=d.macro_f1.mean(), rho=np.mean([stats.spearmanr(e.fitness, e.macro_f1)[0] for _, e in d.groupby("seed")])))).round(3)); print(m.groupby("dataset").apply(lambda d: round(np.mean([stats.spearmanr(e.fitness, e.macro_f1)[0] for _, e in d.groupby("seed")]), 3)))
# sparse random search at the larger size (added after the results of `big` were seen)
S = rd("stage8_bigsparse_runs"); st = b[b.gmode == "std"]
c = pd.concat([gaps(S, pd.concat([b[b.algo == "RS"].assign(algo=a) for a in S.algo.unique()]), ["dataset", "algo"], ["size", "macro_f1", "fitness"], "bigsparse:-RS")])
print(S.groupby(["dataset", "algo"])[["size", "macro_f1", "fitness"]].mean().round(3)); print(c.round(4).to_string()); o = [c]
for q in ("RS-p12", "RS-p25"):
    x = vs_rs(st[st.algo != "RS"], S[S.algo == q], ["macro_f1", "fitness"], f"big:std-{q}"); o.append(x); print(x.round(4).to_string())
pd.concat(o).to_csv("results/stage8b_sparse_gaps.csv", index=False)
