"""Stage 2 data preparation: clean, deduplicate, then draw one train/validation/test sample per seed.

Order of operations (it matters): identifiers are dropped, exact duplicates (features + class) are
removed, and only then are the three splits drawn, so no row can sit on both sides of a split.
Per seed the three splits are disjoint stratified samples of the deduplicated table.

Encoding of columns, all label-free: text columns are replaced by the frequency rank of their value
(one column stays one feature, so D is the number of original columns); non-negative numeric
columns get log1p; everything is standardised with the training split's mean and sd.

Each seed file also stores baselines computed on the untouched test split: all features, a
mutual-information filter at every size k (ranking from the training split), and N_RAND random
subsets at every size k.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, recall_score

N_TR, N_VA, N_TE, SEEDS, KNN, N_RAND = 1000, 400, 4000, 30, 5, 10
FLOOR = dict(tr=20, va=10, te=40)                       # minimum rows per class in each split
OUT = "data/prepared"


def load(name):
    if name == "unsw":
        df = pd.concat([pd.read_csv("data/unsw_nb15/train.csv"), pd.read_csv("data/unsw_nb15/test.csv")])
        return df.drop(columns=["id", "label"]), "attack_cat"
    if name == "ton":
        df = pd.read_csv("data/ton_iot/train_test_network.csv", low_memory=False)
        return df.drop(columns=["src_ip", "dst_ip", "label"]), "type"
    if name == "cic":
        df = pd.concat([pd.read_parquet("data/ciciot2023/random/train-00000-of-00001.parquet"),
                        pd.read_parquet("data/ciciot2023/random/test-00000-of-00001.parquet")])
        return df.drop(columns=["Label", "label"]), "attack_class"
    raise ValueError(name)


def clean(name):
    df, ycol = load(name)
    n_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    y, classes = pd.factorize(df[ycol], sort=True)
    X = df.drop(columns=[ycol])
    cols = list(X.columns)
    out = np.zeros(X.shape, dtype=np.float32)
    for j, c in enumerate(cols):
        s = X[c]
        if s.dtype == object or s.dtype == bool:
            rank = {v: i for i, v in enumerate(s.astype(str).value_counts().index)}
            out[:, j] = s.astype(str).map(rank).values
        else:
            v = s.values.astype(np.float64)
            v = np.nan_to_num(v, nan=0.0, posinf=np.nanmax(v[np.isfinite(v)]), neginf=0.0)
            out[:, j] = np.log1p(v) if v.min() >= 0 else v
    # a column that is constant after cleaning carries nothing; keep it (it is still a feature the
    # optimiser may pick) but report it
    info = dict(dataset=name, rows_raw=n_raw, rows_dedup=len(df), dup_share=1 - len(df) / n_raw, D=len(cols),
                classes=list(map(str, classes)), class_counts=np.bincount(y).tolist(),
                constant_columns=[c for j, c in enumerate(cols) if out[:, j].std() == 0], columns=cols)
    return out, y.astype(np.int16), info


def knn_predict(Xtr, ytr, Xq, n_classes):
    from sbias.knn import predict
    return predict(Xtr, ytr, Xq, n_classes, KNN).astype(np.int16)


def score(Xtr, ytr, Xte, yte, mask, n_classes):
    """macro-F1, worst-class recall and accuracy of 5-NN on the test split with the given mask."""
    m = mask.astype(bool)
    if not m.any():
        return 0.0, 0.0, 0.0
    p = knn_predict(Xtr[:, m], ytr, Xte[:, m], n_classes)
    lab = np.arange(n_classes)
    return (f1_score(yte, p, average="macro", labels=lab, zero_division=0),
            recall_score(yte, p, average=None, labels=lab, zero_division=0).min(), float((p == yte).mean()))


def split(y, seed, name):
    rng = np.random.default_rng([20261210, 2, {"unsw": 1, "ton": 2, "cic": 3}[name], seed])
    cnt = np.bincount(y); p = cnt / cnt.sum()
    idx = {k: [] for k in ("tr", "va", "te")}
    for c in range(len(cnt)):
        rows = rng.permutation(np.flatnonzero(y == c))
        want = {k: max(FLOOR[k], int(round(p[c] * n))) for k, n in (("tr", N_TR), ("va", N_VA), ("te", N_TE))}
        tot = sum(want.values())
        if tot > len(rows):                              # rare class: share what exists in proportion
            want = {k: max(2, int(v * len(rows) / tot)) for k, v in want.items()}
        a = want["tr"]; b = a + want["va"]; e = b + want["te"]
        idx["tr"].append(rows[:a]); idx["va"].append(rows[a:b]); idx["te"].append(rows[b:e])
    return {k: rng.permutation(np.concatenate(v)) for k, v in idx.items()}


def one_seed(name, X, y, seed):
    ix = split(y, seed, name)
    mu, sd = X[ix["tr"]].mean(0), X[ix["tr"]].std(0)
    sd = np.where(sd == 0, 1.0, sd)
    Xtr, Xva, Xte = ((X[ix[k]] - mu) / sd for k in ("tr", "va", "te"))
    ytr, yva, yte = (y[ix[k]] for k in ("tr", "va", "te"))
    D, C = X.shape[1], int(y.max()) + 1
    rng = np.random.default_rng([20261210, 3, seed])
    mi = mutual_info_classif(Xtr, ytr, random_state=seed)
    order = np.argsort(-mi, kind="stable")
    full = score(Xtr, ytr, Xte, yte, np.ones(D), C)
    mi_curve = np.zeros((D + 1, 3)); rand_curve = np.zeros((D + 1, N_RAND, 3))
    for k in range(1, D + 1):
        m = np.zeros(D); m[order[:k]] = 1
        mi_curve[k] = score(Xtr, ytr, Xte, yte, m, C)
        for j in range(N_RAND):
            m = np.zeros(D); m[rng.choice(D, k, replace=False)] = 1
            rand_curve[k, j] = score(Xtr, ytr, Xte, yte, m, C)
    np.savez_compressed(f"{OUT}/{name}_seed{seed:02d}.npz", Xtr=Xtr.astype(np.float32), Xva=Xva.astype(np.float32),
                        Xte=Xte.astype(np.float32), ytr=ytr, yva=yva, yte=yte, mi=mi, full=np.array(full),
                        mi_curve=mi_curve, rand_curve=rand_curve)
    return full


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in (sys.argv[1:] or ["unsw", "ton", "cic"]):
        X, y, info = clean(name)
        full = Parallel(n_jobs=-2)(delayed(one_seed)(name, X, y, s) for s in range(SEEDS))
        info.update(n_train=N_TR, n_val=N_VA, n_test=N_TE, seeds=SEEDS,
                    all_features_macro_f1=float(np.mean([f[0] for f in full])),
                    all_features_worst_recall=float(np.mean([f[1] for f in full])),
                    all_features_accuracy=float(np.mean([f[2] for f in full])))
        json.dump(info, open(f"{OUT}/{name}_info.json", "w"), indent=1)
        print({k: v for k, v in info.items() if k != "columns"})


if __name__ == "__main__":
    main()
