"""Run the audit on MEALPY's implementations (pip install mealpy). UNTESTED in the session that
wrote it, because MEALPY could not be installed there: check the first run against the native rows.

The mask is decoded inside the objective, which is how MEALPY is normally used for feature
selection, so the stateful V encoding is not available here.
"""
import numpy as np

_MODELS = {
    "PSO": ("PSO", "OriginalPSO"), "DE": ("DE", "OriginalDE"), "GWO": ("GWO", "OriginalGWO"),
    "WOA": ("WOA", "OriginalWOA"), "SCA": ("SCA", "OriginalSCA"), "HHO": ("HHO", "OriginalHHO"),
    "AOA": ("AOA", "OriginalAOA"),
}


def run_mealpy(algo, ev, N, T, seed):
    import importlib
    from mealpy import FloatVar
    if ev.enc == "V":
        raise ValueError("V encoding needs parent state; not available through MEALPY")
    mod, cls = _MODELS[algo]
    Model = getattr(importlib.import_module(f"mealpy.{'swarm_based' if algo in ('PSO','GWO','WOA','HHO') else 'evolutionary_based' if algo == 'DE' else 'math_based'}.{mod}"), cls)
    problem = dict(obj_func=ev.single, bounds=FloatVar(lb=(ev.lb,) * ev.D, ub=(ev.ub,) * ev.D),
                   minmax="min", log_to=None)
    Model(epoch=T - 1, pop_size=N).solve(problem, seed=seed)
