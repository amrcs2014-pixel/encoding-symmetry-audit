"""Stage 8: real-data checks added after an external pre-review.
  cap   Harris hawks family (HHO, BHHO-S1, QBHHO-Q4) under a hard cap of 3,000 evaluations (T = 71), 5-NN, on the
        prepared samples of Stages 2 and 6: 3 intrusion-detection + 13 UCI datasets, standard / flipped / randomised
  big   intrusion-detection data with 2,000 training and 2,000 validation rows (main study: 1,000 and 400) and at least 40
        rows per class in each split where the class has them; 5-NN; 15 optimisers + random search; standard and flipped
  rf    the subsets returned in Stages 2, 5, 6 and in `big`, scored on the test rows with a random forest (100 trees)
usage: python run_stage8_review.py cap|bigprep|big|bigsparse|rf         (every part resumes)
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, zlib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
PART = sys.argv[1] if len(sys.argv) > 1 else ""; sys.argv = sys.argv[:1]
from prepare_uci import NAMES
GENERIC = ["PSO", "DE", "GWO", "WOA", "SCA", "HHO", "AOA"]
BITS = ["GA", "BPSO", "bGWO1", "bGWO2", "BHHO-S1", "QBHHO-Q4", "BAOA-S1", "BAOA-S1LF"]
IDS = ["unsw", "ton", "cic"]
BIG = "data/prepared_big"


def _register():
    from sbias import optimizers
    from sbias.variants import VARIANTS
    optimizers.ALL.update(VARIANTS); optimizers.BINARY.update(VARIANTS)
    return optimizers


def cap(n, a, g, s):
    o = _register()
    import run_stage2_ids as m
    from sbias.core import Evaluator, BudgetExhausted
    m.Evaluator = lambda *x: Evaluator(*x, max_fe=3000)
    f0 = getattr(cap, "_orig", None) or dict(o.ALL); cap._orig = f0
    def capped(ev, N, T, rng):
        try: f0[a](ev, N, T, rng)
        except BudgetExhausted: pass
    o.ALL[a] = capped
    r = m.one(n if n in IDS else "uci-" + n, a, "thr01" if a in GENERIC else "bits", g, s, 0.01, 71)
    r["dataset"] = n; assert r["evals"] <= 3000
    return r


# ------------------------------------------------------------------ larger samples
def knn_err(Xtr, ytr, Xva, yva, C):
    from sbias.knn import predict
    cache = {}

    def f(M):
        e = np.empty(len(M))
        for i, m in enumerate(M):
            k = m.tobytes()
            if k not in cache:
                b = m.astype(bool); cache[k] = float((predict(Xtr[:, b], ytr, Xva[:, b], C, dtype=np.float32) != yva).mean()) if b.any() else 1.0
            e[i] = cache[k]
        return e
    return f


def bigprep():
    import prepare_stage2_data as p
    p.N_TR, p.N_VA, p.N_TE = 2000, 2000, 4000; p.FLOOR = dict(tr=40, va=40, te=40)
    os.makedirs(BIG, exist_ok=True)
    for n in IDS:
        X, y, _ = p.clean(n)
        for s in range(30):
            ix = p.split(y, s, n); mu, sd = X[ix["tr"]].mean(0), X[ix["tr"]].std(0); sd = np.where(sd == 0, 1, sd)
            np.savez_compressed(f"{BIG}/{n}_seed{s:02d}.npz", **{"X" + k: ((X[ix[k]] - mu) / sd).astype(np.float32) for k in ix}, **{"y" + k: y[ix[k]] for k in ix})
            if s == 0: print(n, {k: np.bincount(y[ix[k]]).tolist() for k in ix}, flush=True)


def big(n, a, g, s):
    o = _register()
    from sbias.core import Evaluator
    from prepare_stage2_data import score
    z = np.load(f"{BIG}/{n}_seed{s:02d}.npz"); Xtr, Xva, Xte = z["Xtr"], z["Xva"], z["Xte"]; ytr, yva, yte = (z[k].astype(np.int64) for k in ("ytr", "yva", "yte"))
    D, C = Xtr.shape[1], int(max(ytr.max(), yva.max(), yte.max())) + 1; err = knn_err(Xtr, ytr, Xva, yva, C)
    rng = np.random.default_rng([20261216, zlib.crc32(f"{n}|{a}|{g}|big".encode()), s]); perm = zz = None
    if g == "flip": zz = np.ones(D, np.uint8)
    elif g == "rand": perm = rng.permutation(D); zz = rng.integers(0, 2, D).astype(np.uint8)
    ev = Evaluator(lambda M: .99 * err(M) + .01 * M.sum(1) / D, D, "thr01" if a in GENERIC else "bits", rng, perm, zz)
    o.ALL[a](ev, 30, 100, rng); m = ev.best_mask; f1, wr, acc = score(Xtr, ytr, Xte, yte, m, C); full = score(Xtr, ytr, Xte, yte, np.ones(D), C)
    return dict(dataset=n, algo=a, gmode=g, seed=s, D=D, size=int(m.sum()), fitness=ev.best_fit, macro_f1=f1, worst_recall=wr, test_acc=acc, full_f1=full[0], evals=ev.n_evals, mask="".join(map(str, m)))


# ------------------------------------------------------------------ random forest on the returned subsets
def rf(src, n, s, masks):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    path = f"{BIG}/{n}" if src == "big" else f"data/prepared/{'uci-' if src == 'uci' else ''}{n}"
    z = np.load(f"{path}_seed{s:02d}.npz"); ytr, yte = z["ytr"].astype(int), z["yte"].astype(int); C = int(max(ytr.max(), z["yva"].max(), yte.max())) + 1; out = []
    for k in masks:
        b = np.array(list(k)) == "1"
        p = RandomForestClassifier(100, random_state=0, n_jobs=1).fit(z["Xtr"][:, b], ytr).predict(z["Xte"][:, b])
        out.append(dict(src=src, dataset=n, seed=s, mask=k, rf_f1=f1_score(yte, p, average="macro", labels=np.arange(C), zero_division=0)))
    return out


def rf_one(src, n, s, k): return rf(src, n, s, [k])


def blocks(f, J, keys, out, size=330, jobs=-2):
    old = pd.read_csv(out, dtype={"mask": str}) if os.path.exists(out) else pd.DataFrame()
    done = set(zip(*(old[k] for k in keys))) if len(old) else set(); J = [j for j in J if tuple(j[:len(keys)]) not in done]; t = time.time()
    print(f"{PART}: {len(done)} done, {len(J)} to run", flush=True)
    with Parallel(n_jobs=jobs) as pool:
        for i in range(0, len(J), size):
            r = pool(delayed(f)(*j) for j in J[i:i + size]); r = [y for x in r for y in (x if isinstance(x, list) else [x])]
            old = pd.concat([old, pd.DataFrame(r)]); old.to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out); print(f"{i + size}/{len(J)} {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    M3 = ("std", "flip", "rand"); K = ["dataset", "algo", "gmode", "seed"]
    if PART == "cap": blocks(cap, [(n, a, g, s) for s in range(30) for n in IDS + NAMES for a in ("HHO", "BHHO-S1", "QBHHO-Q4") for g in M3], K, "results/stage8_cap_runs.csv")
    if PART == "bigprep": bigprep()
    if PART == "big": blocks(big, [(n, a, g, s) for s in range(30) for n in IDS for a in GENERIC + BITS + ["RS"] for g in (("std", "flip") if a != "RS" else ("std",))], K, "results/stage8_big_runs.csv", size=110)
    if PART == "bigsparse":      # added after the results of `big` were seen: is the gain on UNSW-NB15 available to sparse sampling alone?
        blocks(big, [(n, a, "std", s) for s in range(30) for n in IDS for a in ("RS-p25", "RS-p12")], K, "results/stage8_bigsparse_runs.csv", size=110)
    if PART == "rf":
        J = []
        for src, fs in (("ids", ["stage2_runs", "stage5_ids_runs"]), ("uci", ["stage6_uci_runs"]), ("big", ["stage8_big_runs"])):
            if not all(os.path.exists(f"results/{f}.csv") for f in fs): continue
            d = pd.concat([pd.read_csv(f"results/{f}.csv", dtype={"mask": str}) for f in fs])
            J += [(src, n, s, k) for (n, s), x in d.groupby(["dataset", "seed"]) for k in sorted(set(x["mask"]))]
        blocks(rf_one, J, ["src", "dataset", "seed", "mask"], "results/stage8_rf.csv", size=2000)      # one job per mask, so a partly scored seed is completed
