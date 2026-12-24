"""Replication check for atlas rows: new seeds, more runs, and an independent landscape hash
(BLAKE2b instead of splitmix64). Used to tell a chance flag on a control row from a real effect."""
import hashlib, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import sbias.runner as runner
from sbias.stats import f0_metrics
from sbias.core import f0_factory as SPLITMIX

ROWS = [("GA", "bits", 50), ("DE", "thr_sym", 20), ("DE", "thr_sym", 100), ("DE", "thr_sym", 300),
        ("RS", "bits", 50), ("GWO", "thr01", 50), ("SCA", "thr01", 50), ("AOA", "thr01", 50), ("WOA", "thr01", 50)]


def blake_factory(seed):
    key = int(seed).to_bytes(8, "little")

    def f(M):
        P = np.packbits(M, axis=1)
        return np.array([int.from_bytes(hashlib.blake2b(p.tobytes(), digest_size=8, key=key).digest(), "little")
                         for p in P]) / 2.0 ** 64
    return f


def job(algo, enc, D, R, use_blake):
    runner.BASE_SEED = 31337
    runner.f0_factory = blake_factory if use_blake else SPLITMIX   # set both ways: workers are reused
    r = runner.run_config(algo, enc, D, 30, 100, R)
    return dict(algo=algo, enc=enc, D=D, R=R, hash="blake2b" if use_blake else "splitmix64",
                **f0_metrics(r["sizes"], r["freq"], D))


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    out = Parallel(n_jobs=-2)(delayed(job)(a, e, D, R, b) for (a, e, D) in ROWS for b in (False, True))
    df = pd.DataFrame(out)
    df.to_csv("results/stage1_replication.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[["algo", "enc", "D", "hash", "mean_size", "shift_null_sd", "p_mean", "var_ratio", "p_disp"]].round(4).to_string())
