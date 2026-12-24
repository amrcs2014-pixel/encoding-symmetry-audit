"""Stage 2 preview on offline data (NOT the intrusion-detection study).

Wisconsin breast-cancer data bundled with scikit-learn (30 features) plus 30 probe features, each a
row-permuted copy of a real column, so D = 60 and half of the features are irrelevant by
construction. Per seed: stratified 50/25/25 train/validation/test split, standardised on train.
Wrapper fitness = 0.99 * validation error of 5-NN + 0.01 * |S|/D. The test split is used only to
score the returned subset. Every optimiser runs under standard, flipped and randomised encoding.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                                 # one BLAS thread per worker process
import sys, time, zlib
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sbias.core import Evaluator
from sbias.optimizers import ALL, CONTINUOUS
from sbias.stats import holm

N, T, SEEDS, KNN = 30, 100, 30, 5
BACKEND = sys.argv[1] if len(sys.argv) > 1 else "native"      # 'native' or 'mealpy'
SUF = "" if BACKEND == "native" else "_" + BACKEND


def make_task(seed):
    X, y = load_breast_cancer(return_X_y=True)
    rng = np.random.default_rng([20261210, 99, seed])
    X = np.hstack([X, np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])])
    col = rng.permutation(X.shape[1])                    # probes are not all at the end
    X, is_probe = X[:, col], col >= 30
    Xtr, Xr, ytr, yr = train_test_split(X, y, test_size=0.5, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xr, yr, test_size=0.5, stratify=yr, random_state=seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    D = X.shape[1]
    # per-feature squared differences, flattened to (query*train, D) so a batch of masks is one product
    Dva = ((Xva[:, None, :] - Xtr[None, :, :]) ** 2).reshape(-1, D).astype(np.float32)
    Dte = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).reshape(-1, D).astype(np.float32)
    ntr = len(ytr)

    def errs(Dq, yq, M):
        d = (Dq @ M.T.astype(np.float32)).reshape(len(yq), ntr, len(M))
        nn = np.argpartition(d, KNN, axis=1)[:, :KNN, :]
        e = ((ytr[nn].mean(axis=1) > 0.5).astype(int) != yq[:, None]).mean(axis=0)
        return np.where(M.sum(axis=1) == 0, 1.0, e)

    def f(M):
        return 0.99 * errs(Dva, yva, M) + 0.01 * M.sum(axis=1) / D
    return f, (lambda m: float(errs(Dte, yte, m[None, :])[0])), is_probe, D


def one(algo, enc, gmode, seed):
    f, test_err, is_probe, D = make_task(seed)
    rng = np.random.default_rng([20261210, zlib.crc32((f"{algo}|{enc}|{gmode}" + SUF).encode()), seed])
    perm = z = None
    if gmode == "flip":
        z = np.ones(D, dtype=np.uint8)
    elif gmode == "rand":
        perm = rng.permutation(D); z = rng.integers(0, 2, D).astype(np.uint8)
    ev = Evaluator(f, D, enc, rng, perm, z)
    if BACKEND == "mealpy":
        from sbias.mealpy_adapter import run_mealpy
        run_mealpy(algo, ev, N, T, int(rng.integers(0, 2**31 - 1)))
    else:
        ALL[algo](ev, N, T, rng)
    m = ev.best_mask
    return dict(algo=algo, enc=enc, gmode=gmode, seed=seed, size=int(m.sum()), probes=int(m[is_probe].sum()),
                fitness=ev.best_fit, test_acc=1 - test_err(m), evals=ev.n_evals)


def main():
    t0 = time.time()
    G = [(a, "thr01", g) for a in CONTINUOUS for g in ("std", "flip", "rand")]
    if BACKEND == "native":                                  # binary controls exist only natively
        G += [(a, "bits", g) for a in ("GA", "BPSO") for g in ("std", "flip", "rand")]
        G += [(a, "bits", "std") for a in ("RS", "RS-p25", "RS-p12")]
    rows = Parallel(n_jobs=-2, verbose=1)(delayed(one)(a, e, g, s) for (a, e, g) in G for s in range(SEEDS))
    f, test_err, is_probe, D = make_task(0)
    full = [1 - make_task(s)[1](np.ones(D, dtype=np.uint8)) for s in range(SEEDS)]
    runs = pd.DataFrame(rows)
    runs.to_csv(f"results/stage2_preview_runs{SUF}.csv", index=False)
    summ = runs.groupby(["algo", "enc", "gmode"]).agg(size=("size", "mean"), size_sd=("size", "std"),
                                                       probes=("probes", "mean"), fitness=("fitness", "mean"),
                                                       test_acc=("test_acc", "mean"), test_acc_sd=("test_acc", "std"),
                                                       evals=("evals", "mean")).reset_index()
    summ.to_csv(f"results/stage2_preview_summary{SUF}.csv", index=False)
    gaps = []
    for (a, e), d in runs.groupby(["algo", "enc"]):
        s = d[d.gmode == "std"].set_index("seed")
        for other in ("flip", "rand"):
            o = d[d.gmode == other].set_index("seed")
            if o.empty:
                continue
            row = dict(algo=a, versus=other)
            for c in ("size", "fitness", "test_acc"):
                diff = (o[c] - s[c]).values
                row[c + "_gap"] = diff.mean()
                row["p_" + c] = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            gaps.append(row)
    gp = pd.DataFrame(gaps)
    for c in ("p_size", "p_fitness", "p_test_acc"):
        gp[c + "_holm"] = holm(gp[c].values)
    gp.to_csv(f"results/stage2_preview_gaps{SUF}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(f"{time.time()-t0:.0f} s; all {D} features: test accuracy {np.mean(full):.4f} (sd {np.std(full, ddof=1):.4f})")
    print(summ.round(4)); print(gp.round(4))


if __name__ == "__main__":
    main()
