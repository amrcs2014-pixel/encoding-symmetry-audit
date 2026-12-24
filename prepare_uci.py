"""Stage 6 data: UCI datasets. Selection rule, fixed before any run (2026-12-13):
every UCI dataset used by Too et al. 2019 (Table 3) or Xu et al. 2023 (Table 3) with 30 <= D <= 300
features and at least 150 instances. The upper limit on D is computational; it excludes LSVT, Parkinson,
CNAE-9 and Receptor (the first also has < 150 instances). "Msplice" (240 features) is taken to be the
splice-junction data with four indicator columns per position, "Hillvalley" (606 rows) the training file
without noise; these two identifications are mine.

Missing values: column median of the training split. Exact duplicates removed, classes with fewer than 10
rows dropped. Per seed: stratified 50/20/30 split, capped at 500 / 250 / 1500 rows. Columns standardised with
the training split. Files are written in the Stage 2 format to data/prepared/uci-<name>_seedNN.npz.
"""
import json, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import prepare_stage2_data as P

R = "data/uci/x/"
FR, CAP = dict(tr=.5, va=.2, te=.3), dict(tr=500, va=250, te=1500)


def rd(f, **k):
    return pd.read_csv(R + f, header=None, na_values="?", **k)


def load(n):
    if n == "wdbc":        d = rd("17/wdbc.data"); return d.iloc[:, 2:], d[1]
    if n == "wpbc":        d = rd("16/wpbc.data"); return d.iloc[:, 2:], d[1]
    if n == "dermatology": d = rd("33/dermatology.data"); return d.iloc[:, :-1], d.iloc[:, -1]
    if n == "ionosphere":  d = rd("52/ionosphere.data"); return d.iloc[:, :-1], d.iloc[:, -1]
    if n == "soybean":     d = rd("90/soybean-large.data"); return d.iloc[:, 1:], d[0]
    if n == "landsat":     d = pd.concat([rd("146/sat.trn", sep=" "), rd("146/sat.tst", sep=" ")]); return d.iloc[:, :-1], d.iloc[:, -1]
    if n == "sonar":       d = rd("151/sonar.all-data"); return d.iloc[:, :-1], d.iloc[:, -1]
    if n == "libras":      d = rd("181/movement_libras.data"); return d.iloc[:, :-1], d.iloc[:, -1]
    if n == "hillvalley":  d = pd.read_csv(R + "166/Hill_Valley_without_noise_Training.data"); return d.iloc[:, :-1], d.iloc[:, -1]
    if n == "musk1":       d = rd("74/clean1.data"); return d.iloc[:, 2:-1], d.iloc[:, -1]
    if n == "splice":
        d = rd("69/splice.data"); s = d[2].str.strip()
        return pd.DataFrame(np.array([[float(c == b) for c in x for b in "ACGT"] for x in s])), d[0].str.strip()
    if n == "semeion":
        d = pd.read_csv(R + "178/semeion.data", header=None, sep=r"\s+"); return d.iloc[:, :256], d.iloc[:, 256:266].values.argmax(1)
    if n == "arrhythmia":  d = rd("5/arrhythmia.data"); return d.iloc[:, :-1], d.iloc[:, -1]


NAMES = ["wdbc", "wpbc", "dermatology", "ionosphere", "soybean", "landsat", "sonar", "libras", "hillvalley",
         "musk1", "splice", "semeion", "arrhythmia"]


def clean(n):
    X, y = load(n)
    d = X.reset_index(drop=True).astype(float); d.columns = range(d.shape[1]); d["y"] = np.asarray(y).astype(str)
    raw = len(d); d = d.drop_duplicates(); dd = len(d)
    d = d[d.groupby("y")["y"].transform("size") >= 10]
    y, cl = pd.factorize(d.y, sort=True)
    return d.drop(columns="y").values, y.astype(np.int16), dict(dataset=n, rows_raw=raw, rows_dedup=dd, rows_used=len(d), D=d.shape[1] - 1, classes=len(cl))


def split(y, seed, name):
    rng = np.random.default_rng([20261213, sum(map(ord, name)), seed]); n = len(y)
    out = {k: [] for k in FR}
    s = {k: min(1.0, CAP[k] / (FR[k] * n)) for k in FR}
    for c in np.unique(y):
        r = rng.permutation(np.flatnonzero(y == c)); a, b = round(.5 * len(r)), round(.7 * len(r))
        for k, part in zip(("tr", "va", "te"), (r[:a], r[a:b], r[b:])):
            out[k].append(part[:max(2, round(len(part) * s[k]))])
    return {k: rng.permutation(np.concatenate(v)) for k, v in out.items()}


def one(n, X, y, seed):
    f = f"{P.OUT}/uci-{n}_seed{seed:02d}.npz"                 # resume: keep a file that reads completely
    try:
        with np.load(f) as z:
            return {k: z[k] for k in z.files}["full"]
    except Exception:
        pass
    P.split = split
    tr = split(y, seed, "uci-" + n)["tr"]                     # same call as in one_seed: same rows
    med = np.nan_to_num(np.nanmedian(X[tr], axis=0)); X = np.where(np.isnan(X), med, X)
    return P.one_seed("uci-" + n, X, y, seed)


if __name__ == "__main__":
    I = []
    for n in (sys.argv[1:] or NAMES):
        X, y, info = clean(n)
        full = Parallel(n_jobs=-2)(delayed(one)(n, X, y, s) for s in range(30))
        info.update(missing_share=float(np.isnan(X).mean()), all_features_macro_f1=float(np.mean([f[0] for f in full])),
                    **{"n_" + k: len(v) for k, v in split(y, 0, "uci-" + n).items()})
        I.append(info); print(info, flush=True)
    pd.DataFrame(I).to_csv("data/uci/info.csv", index=False)
