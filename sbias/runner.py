"""Run one configuration (optimiser, encoding, landscape, group action) for R independent runs."""
import zlib
import numpy as np
from .core import Evaluator, BudgetExhausted, f0_factory, fs_factory
from .optimizers import ALL, BINARY

BASE_SEED = 20261210


def _key(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def run_config(algo, enc, D, N, T, R, task="f0", gmode="std", k=None, backend="native",
               sdis="clip", max_fe=None, track=False):
    """task: 'f0' or 'fs' (k relevant features). gmode: 'std', 'flip' or 'rand'.
    Returns per-run arrays. The task instance at run r is the same for every configuration."""
    extra = ([sdis] if sdis != "clip" else []) + ([f"cap{max_fe}"] if max_fe else [])   # defaults keep the old seeds
    cfg = _key(algo, enc, D, N, T, task, gmode, k, backend, *extra)
    uniq = np.zeros(R); flips = []; oob = np.zeros(3)
    sizes = np.zeros(R, dtype=int); fits = np.zeros(R); evals = np.zeros(R, dtype=int)
    eval_size = np.zeros(R); hits = np.zeros(R, dtype=bool); exact = np.zeros(R, dtype=bool)
    freq = np.zeros(D, dtype=int)
    for r in range(R):
        rng = np.random.default_rng([BASE_SEED, cfg, r])
        if task == "f0":
            f, rel = f0_factory(_key("f0", cfg, r)), None      # fresh landscape for every run
        else:
            rel = np.random.default_rng([BASE_SEED, 7, D, k, r]).choice(D, size=k, replace=False)
            f = fs_factory(rel, D)
        perm = z = None
        if gmode == "flip":
            z = np.ones(D, dtype=np.uint8)
        elif gmode == "rand":
            perm = rng.permutation(D); z = rng.integers(0, 2, D).astype(np.uint8)
        ev = Evaluator(f, D, "bits" if algo in BINARY else enc, rng, perm, z, sdis, max_fe, track)
        if backend == "mealpy":
            from .mealpy_adapter import run_mealpy
            run_mealpy(algo, ev, N, T, int(rng.integers(0, 2**31 - 1)))
        else:
            try:
                ALL[algo](ev, N, T, rng)
            except BudgetExhausted:
                pass
        m = ev.best_mask
        sizes[r], fits[r], evals[r] = m.sum(), ev.best_fit, ev.n_evals
        eval_size[r] = ev.size_sum / ev.n_evals
        freq += m
        uniq[r] = len(ev.seen) / ev.n_evals if track else np.nan
        oob += ev.oob
        if ev.flips:
            flips.append(ev.flips)
        if rel is not None:
            hits[r] = m[rel].sum() == k
            exact[r] = hits[r] and m.sum() == k
            fits[r] -= f.optimum                                 # regret
    return dict(algo=algo, enc=enc, D=D, N=N, T=T, R=R, task=task, gmode=gmode, k=k, backend=backend,
                sizes=sizes, fits=fits, evals=evals, eval_size=eval_size, hits=hits, exact=exact, freq=freq,
                uniq=uniq, flips=np.mean(flips, axis=0) if flips and len({len(x) for x in flips}) == 1 else None,
                oob=oob[:2] / max(oob[2], 1), sdis=sdis)
