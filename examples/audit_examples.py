"""How to audit an optimiser with encoding_audit.py. Run from the project root:

    python examples/audit_examples.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from encoding_audit import RandomisedEncoding, audit_fitness_free, flip_test

D, N, T = 60, 30, 100


def mealpy_run(module, cls, lb=0.0, ub=1.0, thr=0.5):
    """A MEALPY optimiser with the usual threshold binarisation, as run(objective, D, seed)."""
    import importlib
    from mealpy import FloatVar
    Model = getattr(importlib.import_module(module), cls)

    def run(objective, D, seed):
        problem = dict(obj_func=lambda x: objective((np.asarray(x) > thr).astype(np.uint8)),
                       bounds=FloatVar(lb=(lb,) * D, ub=(ub,) * D), minmax="min", log_to=None)
        Model(epoch=T - 1, pop_size=N).solve(problem, seed=seed)
    return run


def random_search(objective, D, seed):
    rng = np.random.default_rng(seed)
    objective(rng.integers(0, 2, (N * T, D)).astype(np.uint8))


def toy_objective(r):
    """Saturated feature-selection objective: 5 relevant features of D, 0.99 error + 0.01 size."""
    rel = np.random.default_rng([7, r]).choice(D, 5, replace=False)

    def f(m):
        M = np.atleast_2d(m)
        v = 0.99 * (0.02 + 0.10 * (5 - M[:, rel].sum(1)) / 5) + 0.01 * M.sum(1) / D
        return float(v[0]) if np.ndim(m) == 1 else v
    return f


if __name__ == "__main__":
    opts = {"random search": random_search,
            "MEALPY PSO, [0,1] thr 0.5": mealpy_run("mealpy.swarm_based.PSO", "OriginalPSO"),
            "MEALPY GWO, [0,1] thr 0.5": mealpy_run("mealpy.swarm_based.GWO", "OriginalGWO"),
            "MEALPY GWO, [-1,1] thr 0": mealpy_run("mealpy.swarm_based.GWO", "OriginalGWO", -1.0, 1.0, 0.0)}
    print("1. fitness-free audit (D = %d, 100 runs)" % D)
    for name, run in opts.items():
        for mode in ("standard", "randomised"):
            a = audit_fitness_free(run, D, runs=100, mode=mode, seed=1)
            print(f"   {name:28s} {mode:10s} shift {a['shift_null_sd']:+.2f} null SD (p {a['p_mean']:.3g}), "
                  f"dispersion ratio {a['dispersion_ratio']:.2f} (p {a['p_dispersion']:.3g}), material: {a['material']}")
    print("2. flip test on a toy objective with 5 relevant features (30 runs)")
    for name, run in opts.items():
        rows, _ = flip_test(run, toy_objective, D, runs=30, seed=1)
        for row in rows:
            print(f"   {name:28s} {row['mode']:10s} size {row['size_standard']:.1f} -> {row['size_mode']:.1f} "
                  f"(p {row['p_size_holm']:.3g}), fitness gap {row['fitness_gap']:+.4f} (p {row['p_fitness_holm']:.3g})")
    print("3. using the wrapper in a real run")
    enc = RandomisedEncoding(D, "randomised", seed=0)
    opts["MEALPY GWO, [0,1] thr 0.5"](enc.wrap(toy_objective(0)), D, 0)
    print("   returned subset:", np.flatnonzero(enc.best_subset), "fitness", round(enc.best_fitness, 4))
