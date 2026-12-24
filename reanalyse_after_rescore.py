"""Run after rescore.py: recompute every table that uses a 5-NN test score, then list what changed against
backup_before_rescore/ (largest change of a mean, and every cell whose corrected significance changed)."""
import os, subprocess, sys, numpy as np, pandas as pd
from scipy import stats
from sbias.stats import holm
R, B = "results/", "backup_before_rescore/results/"
run = lambda *a: subprocess.run([sys.executable, *a], check=True, stdout=open(f"{R}reanalysis_{a[0][:-3]}{a[1] if len(a) > 1 else ''}.txt", "w", encoding="utf8"))
for s in ("", "_mealpy", "_sweep"): run(*(["analyse_stage2.py"] + ([s] if s else [])))
from run_stage5_tasks_ids import gaps
rd = lambda p, f: pd.read_csv(p + f + ".csv", dtype={"mask": str}); M = ["size", "fitness", "macro_f1", "worst_recall"]
gaps(rd(R, "stage5_ids_runs"), ["dataset", "algo"], "seed", M).to_csv(R + "stage5_ids_gaps.csv", index=False)
gaps(rd(R, "stage4_symbox_ids_runs"), ["dataset", "algo"], "seed", M).to_csv(R + "stage4_symbox_ids_gaps_new.csv", index=False)
run("analyse_stage6.py"); run("run_stage6c_sparse_rs.py"); run("analyse_stability.py"); run("analyse_stage8.py")
wil = lambda e: stats.wilcoxon(e).pvalue if np.any(np.abs(e) > 1e-12) else 1.


def paired(x, y, key=("dataset", "algo")):
    """x: optimiser rows, y: reference rows (one per dataset and seed)"""
    o = []
    for k, g in x.groupby(list(key)):
        r = y[y.dataset == k[0]].set_index("seed").macro_f1; e = g.set_index("seed").macro_f1 - r.loc[g.seed]; o.append((*k, e.mean(), wil(e.values)))
    T = pd.DataFrame(o, columns=[*key, "gap", "p"]); T["p_holm"] = holm(T.p.values); return T


def vs(p):
    """published variants and the Harris hawks family against random search (3,000 and 4,260 evaluations)"""
    a, v, u, r = rd(p, "stage2_runs"), rd(p, "stage5_ids_runs"), rd(p, "stage6_uci_runs"), rd(p, "stage6b_rs4260_runs"); H = ["HHO", "BHHO-S1", "QBHHO-Q4"]; std = lambda x: x[x.gmode == "std"]
    ids = pd.concat([std(a[a.algo == "HHO"]), std(v)]); o = {"variants-RS3000": paired(std(v), a[a.algo == "RS"])}
    for g in ("flip", "rand"): o[f"variants({g})-RS3000"] = paired(v[v.gmode == g], a[a.algo == "RS"])
    o["HHfamily-RS4260 ids"] = paired(ids[ids.algo.isin(H)], r[r.kind == "knn"]); o["HHfamily-RS4260 uci"] = paired(std(u[u.algo.isin(H)]), r[r.kind == "uci"])
    o["RS4260-RS3000 means"] = pd.concat([r[r.kind == "knn"].groupby("dataset").macro_f1.mean().rename("gap")]).reset_index().assign(algo="RS4260", p_holm=1.)
    return pd.concat([x.assign(test=k) for k, x in o.items()])


V, W = vs(B), vs(R); W.to_csv(R + "rescored_vs_rs.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 900)


def cmp(name, old, new, key, gap="macro_f1_gap", p="p_macro_f1_holm"):
    m = old.merge(new, on=key, suffixes=("_old", "_new")); d = (m[gap + "_new"] - m[gap + "_old"]).abs(); f = (m[p + "_old"] < .05) != (m[p + "_new"] < .05)
    print(f"\n### {name}: {len(m)} cells, largest change of a gap {d.max():.4f}, significant {(m[p + '_old'] < .05).sum()} -> {(m[p + '_new'] < .05).sum()}, status changed in {f.sum()}")
    print(m.loc[f | (m[p + "_new"] < .05), [*key, gap + "_old", gap + "_new", p + "_old", p + "_new"]].round(4).to_string(index=False))


if __name__ == "__main__":
    k2 = ["dataset", "w", "T", "algo", "versus"]
    for s in ("", "_mealpy", "_sweep"): cmp("stage2" + s, rd(B, "stage2_gaps" + s), rd(R, "stage2_gaps" + s), k2)
    cmp("stage2 worst recall", rd(B, "stage2_gaps"), rd(R, "stage2_gaps"), k2, "worst_recall_gap", "p_worst_recall_holm")
    for c in ("mi_f1", "rand_f1", "full_f1"): cmp("stage2 minus " + c, rd(B, "stage2_baselines"), rd(R, "stage2_baselines"), k2[:-1], "minus_" + c, f"p_{c}_holm")
    for c in ("RS", "RS-p25", "RS-p12"): cmp("stage2 F1 minus " + c, rd(B, "stage2_baselines"), rd(R, "stage2_baselines"), k2[:-1], "macro_f1_minus_" + c, f"p_macro_f1_{c}_holm")
    cmp("stage5 variants", rd(B, "stage5_ids_gaps"), rd(R, "stage5_ids_gaps"), ["dataset", "algo", "versus"])
    cmp("UCI cells", rd(B, "stage6_uci_gaps"), rd(R, "stage6_uci_gaps"), ["dataset", "algo", "versus"])
    cmp("sparse RS", rd(B, "stage6c_sparse_vs_rs"), rd(R, "stage6c_sparse_vs_rs"), ["dataset", "algo"], "gap", "p_holm")
    for c in ("RS", "RS-p12", "RS-p25"): cmp("pulled vs " + c, rd(B, "stage6c_pulled_vs_" + c), rd(R, "stage6c_pulled_vs_" + c), ["algo", "dataset"], "gap", "p_holm")
    for t in V.test.unique(): cmp(t, V[V.test == t], W[W.test == t], ["dataset", "algo"], "gap", "p_holm")
    print("\n### symmetric box, 5-NN F1"); print(rd(R, "stage4_symbox_ids_gaps_new")[["dataset", "algo", "versus", "macro_f1_gap", "p_macro_f1_holm", "p_size_holm", "p_fitness_holm"]].round(4).to_string())
    print("\n### standard-encoding means"); print(rd(R, "stage2_runs").query("gmode=='std'").pivot_table(index="algo", columns="dataset", values="macro_f1").round(4).join(rd(B, "stage2_runs").query("gmode=='std'").pivot_table(index="algo", columns="dataset", values="macro_f1").round(4), rsuffix="_old")); print(rd(R, "stage2_runs").groupby("dataset").full_f1.mean().round(4))
    for f in ("stage6_uci_across", "stage6_uci_vs_rs"): print("\n###", f); print(rd(R, f).round(4).to_string())
    print(rd(R, "stage6_uci_runs").groupby("dataset").full_f1.mean().round(3).to_frame("all").join(rd(R, "stage6_uci_runs").query("algo=='RS'").groupby("dataset").macro_f1.mean().round(3)))
