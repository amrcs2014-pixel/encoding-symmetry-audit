"""Stage 2: consequence study on intrusion-detection data (UNSW-NB15, TON_IoT, CICIoT2023).

Run prepare_stage2_data.py first. Per seed the data sample is fixed, so every optimiser, encoding
and group action sees the same train/validation/test rows and comparisons are paired by seed.

Wrapper fitness = (1 - w) * validation error of 5-NN + w * |S|/D, selection uses train and
validation only; the returned subset is scored once on the test split.
Group actions: std, flip (1 means "drop"), shuf (columns permuted), rand (permuted + random flips).

usage: python run_stage2_ids.py [main|sweep] [native|mealpy] [datasets...]
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, zlib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sbias.core import Evaluator
from sbias.optimizers import ALL, CONTINUOUS, BINARY
from prepare_stage2_data import score, KNN

N, SEEDS = 30, 30
MODE = sys.argv[1] if len(sys.argv) > 1 else "main"
BACKEND = sys.argv[2] if len(sys.argv) > 2 else "native"
DATASETS = sys.argv[3:] or ["unsw", "ton", "cic"]
GMODES = ("std", "flip", "shuf", "rand")


def make_task(name, seed, w):
    z = np.load(f"data/prepared/{name}_seed{seed:02d}.npz")
    Xtr, Xva, ytr, yva = z["Xtr"], z["Xva"], z["ytr"].astype(int), z["yva"].astype(int)
    D, C, ntr = Xtr.shape[1], int(max(ytr.max(), yva.max(), z["yte"].max())) + 1, len(ytr)
    # per-feature squared differences, one row per feature: a batch of masks is one matrix product
    Dva = np.ascontiguousarray(((Xva[:, None, :] - Xtr[None, :, :]) ** 2).reshape(-1, D).astype(np.float32).T)
    onehot = np.eye(C, dtype=np.int16)[ytr]
    nva = len(yva)
    cache = {}                                           # the error of a mask is deterministic

    def _err(M):
        B = len(M)
        d = (M.astype(np.float32) @ Dva).reshape(B * nva, ntr)
        rows = np.arange(B * nva); votes = np.zeros((B * nva, C), dtype=np.int16)
        for _ in range(KNN):                             # K nearest by repeated argmin (ties: lowest index)
            j = d.argmin(axis=1); votes += onehot[j]; d[rows, j] = np.inf
        e = (votes.argmax(axis=1).reshape(B, nva) != yva[None, :]).mean(axis=1)
        return np.where(M.sum(axis=1) == 0, 1.0, e)

    def val_err(M):
        keys = [m.tobytes() for m in M]
        new = {k: i for i, k in enumerate(keys) if k not in cache}
        if new:
            idx = list(new.values())
            for k, e in zip(new.keys(), _err(M[idx])):
                cache[k] = e
        return np.array([cache[k] for k in keys])

    def f(M):
        return (1 - w) * val_err(M) + w * M.sum(axis=1) / D
    return f, val_err, z, D, C


def one(name, algo, enc, gmode, seed, w=0.01, T=100):
    f, val_err, z, D, C = make_task(name, seed, w)
    rng = np.random.default_rng([20261210, zlib.crc32(f"{name}|{algo}|{enc}|{gmode}|{w}|{T}|{BACKEND}".encode()), seed])
    perm = zz = None
    if gmode == "flip":
        zz = np.ones(D, dtype=np.uint8)
    elif gmode == "shuf":
        perm = rng.permutation(D)
    elif gmode == "rand":
        perm = rng.permutation(D); zz = rng.integers(0, 2, D).astype(np.uint8)
    ev = Evaluator(f, D, "bits" if algo in BINARY else enc, rng, perm, zz)
    if BACKEND == "mealpy":
        from sbias.mealpy_adapter import run_mealpy
        run_mealpy(algo, ev, N, T, int(rng.integers(0, 2**31 - 1)))
    else:
        ALL[algo](ev, N, T, rng)
    m = ev.best_mask
    k = int(m.sum())
    f1, wrec, acc = score(z["Xtr"], z["ytr"].astype(int), z["Xte"], z["yte"].astype(int), m, C)
    return dict(dataset=name, backend=BACKEND, algo=algo, enc=enc, gmode=gmode, seed=seed, w=w, T=T, D=D, size=k,
                fitness=ev.best_fit, val_err=float(val_err(m[None, :])[0]), macro_f1=f1, worst_recall=wrec,
                test_acc=acc, evals=ev.n_evals,
                mi_f1=z["mi_curve"][k, 0], mi_wrec=z["mi_curve"][k, 1],
                rand_f1=z["rand_curve"][k, :, 0].mean(), rand_wrec=z["rand_curve"][k, :, 1].mean(),
                full_f1=z["full"][0], full_wrec=z["full"][1], mask="".join(map(str, m)))


def grid():
    G = []
    if MODE == "main":
        for d in DATASETS:
            G += [(d, a, "thr01", g, 0.01, 100) for a in CONTINUOUS for g in GMODES]
            if BACKEND == "native":
                G += [(d, a, "bits", g, 0.01, 100) for a in ("GA", "BPSO") for g in GMODES]
                G += [(d, a, "bits", "std", 0.01, 100) for a in ("RS", "RS-p25", "RS-p12")]
    else:                                   # sweep of the size weight and of the budget, std vs flip
        for d in DATASETS:
            for w, T in ((0.0, 100), (0.1, 100), (0.01, 30)):
                G += [(d, a, "thr01", g, w, T) for a in CONTINUOUS for g in ("std", "flip")]
                G += [(d, a, "bits", g, w, T) for a in ("GA", "BPSO") for g in ("std", "flip")]
    return G


def main():
    t0 = time.time()
    G = grid()
    rows = Parallel(n_jobs=-2, verbose=1)(delayed(one)(d, a, e, g, s, w, T) for (d, a, e, g, w, T) in G
                                          for s in range(SEEDS))
    suf = ("" if MODE == "main" else "_sweep") + ("" if BACKEND == "native" else "_" + BACKEND)
    out = f"results/stage2_runs{suf}.csv"
    df = pd.DataFrame(rows)
    if os.path.exists(out) and len(sys.argv) > 3:          # partial rerun of some datasets: merge
        old = pd.read_csv(out, dtype={"mask": str})
        df = pd.concat([old[~old.dataset.isin(DATASETS)], df])
    df.to_csv(out, index=False)
    print(f"{len(rows)} runs, {time.time()-t0:.0f} s -> {out}")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(df.pivot_table(index=["dataset", "algo"], columns=["w", "T", "gmode"], values="size").round(1))
    print(df.pivot_table(index=["dataset", "algo"], columns=["w", "T", "gmode"], values="macro_f1").round(3))


if __name__ == "__main__":
    main()
