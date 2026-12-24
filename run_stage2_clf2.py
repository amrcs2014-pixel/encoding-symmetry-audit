"""Stage 2 with a second classifier: the main grid of run_stage2_ids.py with a decision tree (CART,
scikit-learn defaults, random_state=0) inside the wrapper and for the test score. Same prepared
samples, seeds, optimisers, encodings and budget, so the only change is the classifier.

Baselines (all features, mutual-information filter at the returned size, 10 random subsets at the
returned size) are recomputed with the tree.

usage: python run_stage2_clf2.py [prepared_dir] [suffix] [datasets...]
       defaults: data/prepared  _dt  unsw ton cic     -> results/stage2_runs{suffix}.csv
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, zlib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, recall_score
from sbias.core import Evaluator
from sbias.optimizers import ALL, CONTINUOUS, BINARY

N, SEEDS, T, W = 30, 30, 100, 0.01
PREP = sys.argv[1] if len(sys.argv) > 1 else "data/prepared"
SUF = sys.argv[2] if len(sys.argv) > 2 else "_dt"
DATASETS = sys.argv[3:] or ["unsw", "ton", "cic"]
GMODES = ("std", "flip", "shuf", "rand")


def tree():
    return DecisionTreeClassifier(random_state=0)


def test_score(z, m, C):
    m = m.astype(bool)
    if not m.any():
        return 0.0, 0.0
    p = tree().fit(z["Xtr"][:, m], z["ytr"]).predict(z["Xte"][:, m])
    lab = np.arange(C)
    return (f1_score(z["yte"], p, average="macro", labels=lab, zero_division=0),
            recall_score(z["yte"], p, average=None, labels=lab, zero_division=0).min())


def one(name, algo, enc, gmode, seed):
    z = dict(np.load(f"{PREP}/{name}_seed{seed:02d}.npz"))
    for k in ("ytr", "yva", "yte"):
        z[k] = z[k].astype(int)
    Xtr, Xva, ytr, yva = z["Xtr"], z["Xva"], z["ytr"], z["yva"]
    D, C = Xtr.shape[1], int(max(ytr.max(), yva.max(), z["yte"].max())) + 1
    cache = {}

    def val_err(M):
        out = np.empty(len(M))
        for i, m in enumerate(M):
            k = m.tobytes()
            if k not in cache:
                b = m.astype(bool)
                cache[k] = 1.0 if not b.any() else float((tree().fit(Xtr[:, b], ytr).predict(Xva[:, b]) != yva).mean())
            out[i] = cache[k]
        return out

    def f(M):
        return (1 - W) * val_err(M) + W * M.sum(axis=1) / D

    rng = np.random.default_rng([20261212, zlib.crc32(f"{name}|{algo}|{enc}|{gmode}|dt".encode()), seed])
    perm = zz = None
    if gmode == "flip":
        zz = np.ones(D, dtype=np.uint8)
    elif gmode == "shuf":
        perm = rng.permutation(D)
    elif gmode == "rand":
        perm = rng.permutation(D); zz = rng.integers(0, 2, D).astype(np.uint8)
    ev = Evaluator(f, D, "bits" if algo in BINARY else enc, rng, perm, zz)
    ALL[algo](ev, N, T, rng)
    m = ev.best_mask
    k = int(m.sum())
    f1, wrec = test_score(z, m, C)
    full = test_score(z, np.ones(D, dtype=np.uint8), C)
    order = np.argsort(-z["mi"], kind="stable")
    mi_mask = np.zeros(D, dtype=np.uint8); mi_mask[order[:k]] = 1
    mi = test_score(z, mi_mask, C)
    r2 = np.random.default_rng([20261212, 9, seed, k])          # the same random subsets for every method at (seed, k)
    rnd = []
    for _ in range(10):
        rm = np.zeros(D, dtype=np.uint8); rm[r2.choice(D, size=k, replace=False)] = 1
        rnd.append(test_score(z, rm, C))
    rnd = np.array(rnd) if k > 0 else np.zeros((1, 2))
    return dict(dataset=name, backend="native-dt", algo=algo, enc=enc, gmode=gmode, seed=seed, w=W, T=T, D=D, size=k,
                fitness=ev.best_fit, val_err=float(val_err(m[None, :])[0]), macro_f1=f1, worst_recall=wrec,
                test_acc=np.nan, evals=ev.n_evals, mi_f1=mi[0], mi_wrec=mi[1], rand_f1=rnd[:, 0].mean(),
                rand_wrec=rnd[:, 1].mean(), full_f1=full[0], full_wrec=full[1], mask="".join(map(str, m)))


def main():
    t0 = time.time()
    G = []
    for d in DATASETS:
        G += [(d, a, "thr01", g) for a in CONTINUOUS for g in GMODES]
        G += [(d, a, "bits", g) for a in ("GA", "BPSO") for g in GMODES]
        G += [(d, a, "bits", "std") for a in ("RS", "RS-p25", "RS-p12")]
    seeds = int(os.environ.get("SEEDS", SEEDS))
    rows = Parallel(n_jobs=-2, verbose=1)(delayed(one)(d, a, e, g, s) for (d, a, e, g) in G for s in range(seeds))
    out = f"results/stage2_runs{SUF}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} runs, {time.time()-t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
