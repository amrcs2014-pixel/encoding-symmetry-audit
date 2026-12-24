"""Stage 6: the encoding audit on 13 UCI datasets (see prepare_uci.py for the selection rule).
Nine generic optimisers (thr01 / bits), six published binary variants, uniform random search; standard, flipped
and randomised encoding; 5-NN, w = 0.01, N = 30, T = 100, 30 seeds paired by seed. Results are saved after
every block and a rerun resumes.

Analysis fixed in advance (analyse_stage6.py): (1) per dataset and optimiser, paired Wilcoxon on subset size
and test macro-F1, Holm over all cells of one metric; (2) across datasets, Wilcoxon signed-rank on the 13
dataset means, Holm over optimisers and modes; (3) each optimiser against random search across datasets.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import sys; sys.argv = sys.argv[:1]
import pandas as pd
from joblib import Parallel, delayed
from prepare_uci import NAMES

GENERIC = ["PSO", "DE", "GWO", "WOA", "SCA", "HHO", "AOA"]
BITS = ["GA", "BPSO", "bGWO1", "bGWO2", "BHHO-S1", "QBHHO-Q4", "BAOA-S1", "BAOA-S1LF"]
OUT = "results/stage6_uci_runs.csv"


def run(n, a, g, s):
    from sbias import optimizers
    from sbias.variants import VARIANTS
    optimizers.ALL.update(VARIANTS); optimizers.BINARY.update(VARIANTS)
    import run_stage2_ids as m
    r = m.one("uci-" + n, a, "thr01" if a in GENERIC else "bits", g, s, 0.01, 100)
    r["dataset"] = n
    return r


if __name__ == "__main__":
    J = [(n, a, g, s) for s in range(30) for n in NAMES for a in GENERIC + BITS for g in ("std", "flip", "rand")]
    J += [(n, "RS", "std", s) for n in NAMES for s in range(30)]
    old = pd.read_csv(OUT, dtype={"mask": str}) if os.path.exists(OUT) else pd.DataFrame()
    done = set(zip(old.dataset, old.algo, old.gmode, old.seed)) if len(old) else set()
    J = [j for j in J if j not in done]
    print(f"{len(done)} done, {len(J)} to run", flush=True)
    with Parallel(n_jobs=-2) as pool:
        for i in range(0, len(J), 330):
            old = pd.concat([old, pd.DataFrame(pool(delayed(run)(*j) for j in J[i:i + 330]))])
            old.to_csv(OUT + ".tmp", index=False); os.replace(OUT + ".tmp", OUT)
            print(f"{len(old)} saved", flush=True)
