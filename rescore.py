"""Score every stored subset again with sbias.knn (direct squared differences). The 5-NN test scores written by the
first version of prepare_stage2_data.knn_predict came from |a|^2+|b|^2-2ab in single precision. The searches are not
affected: the validation error in run_stage2_ids.make_task sums direct squared differences.
Rewrites macro_f1, worst_recall, test_acc, and mi_*, rand_*, full_* in the 5-NN result files, and the stored baseline
curves (data/prepared_scores/). Originals: backup_before_rescore/."""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
import glob, numpy as np, pandas as pd
from joblib import Parallel, delayed
from prepare_stage2_data import score, N_RAND
from prepare_uci import NAMES
IDS = ["unsw", "ton", "cic"]; B = "backup_before_rescore/results/"; O = "data/prepared_scores"
F = ["stage2_runs", "stage2_runs_mealpy", "stage2_runs_sweep", "stage4_symbox_ids_runs", "stage5_ids_runs", "stage6_uci_runs", "stage6b_rs4260_runs", "stage6c_sparse_runs", "stage8_cap_runs"]


def job(n, s, masks):
    z = np.load(f"data/prepared/{'' if n in IDS else 'uci-'}{n}_seed{s:02d}.npz"); Xtr, Xte = z["Xtr"], z["Xte"]; ytr, yte = z["ytr"].astype(int), z["yte"].astype(int)
    D, C = Xtr.shape[1], int(max(ytr.max(), z["yva"].max(), yte.max())) + 1; sc = lambda m: score(Xtr, ytr, Xte, yte, m, C)
    r = [(n, s, k, *sc(np.array(list(k)) == "1")) for k in masks]
    f = f"{O}/{n}_seed{s:02d}.npz"
    if not os.path.exists(f):
        rng = np.random.default_rng([20261210, 3, s]); order = np.argsort(-z["mi"], kind="stable"); mi = np.zeros((D + 1, 3)); ra = np.zeros((D + 1, N_RAND, 3))
        for k in range(1, D + 1):
            m = np.zeros(D); m[order[:k]] = 1; mi[k] = sc(m)
            for j in range(N_RAND): m = np.zeros(D); m[rng.choice(D, k, replace=False)] = 1; ra[k, j] = sc(m)
        np.savez_compressed(f, full=np.array(sc(np.ones(D))), mi_curve=mi, rand_curve=ra, old_full=z["full"], old_mi=z["mi_curve"], old_rand=z["rand_curve"])
    return r


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); T = {f: pd.read_csv(B + f + ".csv", dtype={"mask": str}) for f in F}
    for f, t in T.items(): print(f, len(t), "k-NN only" if "kind" not in t else t.kind.unique(), t.dataset.unique()[:4])
    U = {}
    for f, t in T.items():
        if "kind" in t: t = t[t.kind != "dt"]
        for n, s, m in zip(t.dataset.str.replace("uci-", ""), t.seed, t["mask"]): U.setdefault((n, s), set()).add(m)
    R = Parallel(n_jobs=-2)(delayed(job)(n, s, sorted(m)) for (n, s), m in U.items())
    S = pd.DataFrame([x for r in R for x in r], columns=["n", "seed", "mask", "a", "b", "c"]).set_index(["n", "seed", "mask"])
    Z = {(n, s): np.load(f"{O}/{n}_seed{s:02d}.npz") for n, s in U}; Z = {k: {q: v[q] for q in v.files} for k, v in Z.items()}
    out = []
    for f, t in T.items():
        n = t.dataset.str.replace("uci-", ""); k = np.ones(len(t), bool) if "kind" not in t else (t.kind != "dt").values
        x = S.reindex(pd.MultiIndex.from_arrays([n, t.seed, t["mask"]])); old = t.macro_f1.copy()
        for c, q in (("macro_f1", "a"), ("worst_recall", "b"), ("test_acc", "c")):
            if c in t: t.loc[k, c] = x[q].values[k]
        for c, g in (("mi_f1", lambda z, j: z["mi_curve"][j, 0]), ("mi_wrec", lambda z, j: z["mi_curve"][j, 1]), ("rand_f1", lambda z, j: z["rand_curve"][j, :, 0].mean()),
                     ("rand_wrec", lambda z, j: z["rand_curve"][j, :, 1].mean()), ("full_f1", lambda z, j: z["full"][0]), ("full_wrec", lambda z, j: z["full"][1])):
            if c in t: t[c] = [g(Z[a, s], j) if u else v for a, s, j, u, v in zip(n, t.seed, t["size"], k, t[c])]
        t.to_csv(f"results/{f}.csv", index=False); e = (t.macro_f1 - old)[k]; assert e.notna().all()
        out.append(pd.DataFrame(dict(file=f, dataset=n[k], d=e)))
    e = pd.concat(out); print(e.groupby(["file", "dataset"]).d.agg(["mean", "std", "min", "max", lambda x: (x.abs() > 1e-9).mean()]).round(4).to_string())
    print(pd.DataFrame([(n, s, z["full"][0] - z["old_full"][0]) for (n, s), z in Z.items()], columns=["n", "s", "d"]).groupby("n").d.agg(["mean", "min", "max"]).round(4))
