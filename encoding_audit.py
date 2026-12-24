"""Encoding-symmetry audit for binary (feature-selection) optimisers. Single file, numpy + scipy.

A feature mask can be written in 2^D * D! equivalent ways: any column order, and for each column
either "1 = keep" or "1 = drop". A fair optimiser should not care which one it is given. This file
provides

    RandomisedEncoding      the wrapper: hides the task behind a random column order and random
                            per-column polarity, and maps the result back
    audit_fitness_free      runs an optimiser on a landscape with no structure and tests whether
                            the size of the returned subset departs from Binomial(D, 1/2)
    flip_test               runs an optimiser on a real objective under the standard, flipped and
                            randomised encodings, paired by run, and tests the gaps

The wrapper itself is three lines:

    perm, z = rng.permutation(D), rng.integers(0, 2, D)
    wrapped = lambda m: objective(m[perm] ^ z)        # the optimiser sees `wrapped`
    subset  = best_m[perm] ^ z                        # map the optimiser's answer back

Everything is written in terms of 0/1 masks. A continuous optimiser is audited together with its
binarisation: put the decoding (threshold, transfer function) inside the `run` callable.
"""
import numpy as np
from scipy import stats

__all__ = ["RandomisedEncoding", "fitness_free_landscape", "audit_fitness_free", "flip_test", "holm"]


class RandomisedEncoding:
    """Group action on masks: task_mask = optimiser_mask[perm] XOR z.

    mode = "standard"   identity (for paired comparisons)
           "flipped"    z = 1 for every column: 1 means "drop"
           "shuffled"   random column order, standard polarity
           "randomised" random column order and random polarity per column (the repair)
    """

    def __init__(self, D, mode="randomised", seed=None):
        rng = np.random.default_rng(seed)
        self.D, self.mode = D, mode
        self.perm = rng.permutation(D) if mode in ("shuffled", "randomised") else np.arange(D)
        if mode == "randomised":
            self.z = rng.integers(0, 2, D).astype(np.uint8)
        elif mode == "flipped":
            self.z = np.ones(D, dtype=np.uint8)
        elif mode in ("standard", "shuffled"):
            self.z = np.zeros(D, dtype=np.uint8)
        else:
            raise ValueError(mode)
        self.best_fitness, self.best_subset, self.n_evals = np.inf, None, 0

    def to_task(self, m):
        """Optimiser-side mask(s) -> task-side mask(s). Accepts shape (D,) or (n, D)."""
        m = np.asarray(m).astype(np.uint8)
        return m[..., self.perm] ^ self.z

    def to_optimiser(self, m):
        """Inverse of to_task."""
        m = np.asarray(m).astype(np.uint8) ^ self.z
        out = np.empty_like(m)
        out[..., self.perm] = m
        return out

    def wrap(self, objective):
        """objective(task mask) -> objective(optimiser mask). The wrapped function also records the
        best task-side mask it has seen (`best_subset`), which is the answer to report."""
        def wrapped(m):
            t = self.to_task(m)
            fit = objective(t)
            f1, t2 = np.atleast_1d(fit), np.atleast_2d(t)
            i = int(np.argmin(f1))
            if f1[i] < self.best_fitness:
                self.best_fitness, self.best_subset = float(f1[i]), t2[i].copy()
            self.n_evals += len(f1)
            return fit
        return wrapped


# ---------------------------------------------------------------- fitness-free landscape

_G, _M1, _M2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)


def _mix(z):
    with np.errstate(over="ignore"):
        z = z + _G
        z = (z ^ (z >> _S30)) * _M1
        z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


def fitness_free_landscape(seed):
    """Every mask gets a fixed pseudo-random value in [0, 1): there is nothing to find, so any
    regularity in what an optimiser returns comes from the optimiser and its encoding."""
    s = _mix(np.array([seed], dtype=np.uint64))[0]

    def f(m):
        m = np.asarray(m).astype(np.uint8)
        M = np.atleast_2d(m)
        P = np.packbits(M, axis=1)
        W = -(-P.shape[1] // 8)
        buf = np.zeros((len(M), W * 8), dtype=np.uint8)
        buf[:, :P.shape[1]] = P
        words = buf.view(np.uint64)
        h = np.full(len(M), s, dtype=np.uint64)
        for w in range(W):
            h = _mix(h ^ words[:, w])
        v = (_mix(h) >> _S11) * (1.0 / 9007199254740992.0)
        return float(v[0]) if m.ndim == 1 else v
    return f


# ---------------------------------------------------------------- tests

def holm(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    adj = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[o] = np.minimum(adj, 1.0)
    return out


def _dispersion_p(vr, D, R, B=20000, seed=424242):
    rng = np.random.default_rng([seed, D, R])
    null = np.concatenate([rng.binomial(D, 0.5, (2000, R)).var(axis=1, ddof=1) / (D / 4) for _ in range(B // 2000)])
    lo, hi = (np.sum(null <= vr) + 1) / (B + 1), (np.sum(null >= vr) + 1) / (B + 1)
    return min(1.0, 2 * min(lo, hi))


def audit_fitness_free(run, D, runs=200, mode="standard", seed=0):
    """Fitness-free structural-bias test of an optimiser together with its encoding.

    run(objective, D, seed) must run the optimiser once on `objective`, which takes a 0/1 mask of
    length D (or an (n, D) batch) and returns the value(s) to minimise. Its return value is ignored:
    the best mask the objective saw is used, so no optimiser-specific bookkeeping is involved.

    Under the null (no structural bias) the returned subset size is Binomial(D, 1/2).
    Returns the size shift in null SDs (sqrt(D)/2), an exact binomial p-value for the mean, the
    dispersion ratio Var|S| / (D/4) with a Monte Carlo p-value, and a verdict:
    material = |shift| > 1 null SD, or dispersion ratio > 2 or < 0.5.
    """
    sizes = np.zeros(runs, dtype=int)
    freq = np.zeros(D, dtype=int)
    for r in range(runs):
        enc = RandomisedEncoding(D, mode, seed=[seed, 1, r])
        run(enc.wrap(fitness_free_landscape(int(np.random.default_rng([seed, 2, r]).integers(2**62)))), D, int(seed * 100003 + r))
        if enc.best_subset is None:
            raise RuntimeError("the optimiser never called the objective")
        sizes[r] = enc.best_subset.sum(); freq += enc.best_subset
    shift = (sizes.mean() - D / 2) / (np.sqrt(D) / 2)
    vr = sizes.var(ddof=1) / (D / 4)
    out = dict(D=D, runs=runs, mode=mode, mean_size=float(sizes.mean()), shift_null_sd=float(shift),
               p_mean=float(stats.binomtest(int(sizes.sum()), runs * D, 0.5).pvalue),
               dispersion_ratio=float(vr), p_dispersion=float(_dispersion_p(vr, D, runs)),
               freq_min=float(freq.min() / runs), freq_max=float(freq.max() / runs))
    out["material"] = bool(abs(shift) > 1 or vr > 2 or vr < 0.5)
    out["sizes"] = sizes
    return out


def flip_test(run, make_objective, D, runs=30, modes=("flipped", "randomised"), seed=0):
    """Encoding gaps on a real objective, paired by run.

    make_objective(r) returns the task objective for run r (same data split for every encoding).
    run(objective, D, seed) as in audit_fitness_free.
    Returns, for each mode, the mean gap (mode minus standard) in subset size and in best fitness,
    with Wilcoxon signed-rank p-values, Holm-adjusted across the returned rows.
    """
    res = {m: dict(size=np.zeros(runs), fitness=np.zeros(runs)) for m in ("standard",) + tuple(modes)}
    for r in range(runs):
        obj = make_objective(r)
        for m in res:
            enc = RandomisedEncoding(D, m, seed=[seed, 3, r])
            run(enc.wrap(obj), D, int(seed * 100003 + r))
            res[m]["size"][r], res[m]["fitness"][r] = enc.best_subset.sum(), enc.best_fitness
    rows = []
    for m in modes:
        row = dict(mode=m)
        for c in ("size", "fitness"):
            d = res[m][c] - res["standard"][c]
            row[c + "_standard"], row[c + "_mode"], row[c + "_gap"] = res["standard"][c].mean(), res[m][c].mean(), d.mean()
            row["p_" + c] = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        rows.append(row)
    for c in ("size", "fitness"):
        for row, p in zip(rows, holm([row["p_" + c] for row in rows])):
            row["p_" + c + "_holm"] = float(p)
    return rows, res
