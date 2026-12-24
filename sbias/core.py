"""Core objects of the encoding-symmetry audit.

Landscapes   f0 (fitness-free: a fixed pseudo-random value per mask) and a saturated synthetic
             feature-selection objective with a known optimum.
Encodings    how a continuous position becomes a 0/1 mask (threshold, S-shaped, V-shaped).
Group action g = (perm, z): the optimiser's mask m is shown to the task as m[perm] XOR z.
             identity = standard encoding, z = 1 = flipped encoding, random g = randomised encoding.
Evaluator    wraps landscape + encoding + g, and records the best mask ever evaluated. The audit
             uses that record as "the returned subset" for every optimiser, so no optimiser-specific
             bookkeeping can leak into the measurement.
"""
import numpy as np

# name: (lower bound, upper bound, threshold or None)
ENCODINGS = {
    "thr01":   (0.0, 1.0, 0.5),    # standard: [0,1], bit = x > 0.5. Origin = all-zeros corner.
    "thr_neg": (-1.0, 0.0, -0.5),  # same box moved so that the origin is the all-ones corner.
    "thr_sym": (-1.0, 1.0, 0.0),   # origin sits on the threshold: an origin pull has no preferred bit.
    "thr_sym_ge": (-1.0, 1.0, 0.0),  # as thr_sym but bit = x >= 0: the other tie rule
    "S":       (-6.0, 6.0, None),  # bit ~ Bernoulli(sigmoid(x))
    "S01":     (0.0, 1.0, None),   # bit ~ Bernoulli(sigmoid(10(x - 0.5))) on [0,1]: the form found in Stage 3 papers
    "V":       (-6.0, 6.0, None),  # flip parent's bit with probability |tanh(x - x_parent)|
    "Vabs":    (-6.0, 6.0, None),  # flip parent's bit with probability |tanh(x)|: V rule on the position itself
    "bits":    (0.0, 1.0, None),   # native binary optimisers
}
SDIS = ("clip", "reflect", "random", "torus")   # rules for coordinates that leave the box


class BudgetExhausted(Exception):
    """Raised by the evaluator when a hard cap on evaluations is reached."""


_G = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)


def _mix(z):
    """splitmix64 finaliser on a uint64 array (integer overflow wraps, as intended)."""
    z = z + _G
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


def f0_factory(seed):
    """Fitness-free landscape: every mask gets a fixed value in [0,1) with no structure."""
    s = _mix(np.array([seed], dtype=np.uint64))[0]

    def f(M):
        n, d = M.shape
        P = np.packbits(M, axis=1)
        W = -(-P.shape[1] // 8)
        buf = np.zeros((n, W * 8), dtype=np.uint8)
        buf[:, :P.shape[1]] = P
        words = buf.view(np.uint64)
        h = np.full(n, s, dtype=np.uint64)
        for w in range(W):
            h = _mix(h ^ words[:, w])
        return (_mix(h) >> _S11) * (1.0 / 9007199254740992.0)
    return f


def fs_factory(rel, D, w_size=0.01, e0=0.02, e1=0.10):
    """Saturated synthetic objective: error depends only on how many relevant features are missing,
    so every superset of `rel` is equally accurate and the unique optimum is exactly `rel`."""
    k = len(rel)

    def f(M):
        missing = k - M[:, rel].sum(axis=1)
        err = e0 + e1 * missing / k
        return (1 - w_size) * err + w_size * M.sum(axis=1) / D
    f.optimum = (1 - w_size) * e0 + w_size * k / D
    return f


class Evaluator:
    def __init__(self, f, D, enc, rng, perm=None, z=None, sdis="clip", max_fe=None, track=False):
        self.f, self.D, self.enc, self.rng = f, D, enc, rng
        self.lb, self.ub, self.thr = ENCODINGS[enc]
        self.perm, self.z = perm, z
        self.best_fit, self.best_mask = np.inf, None
        self.n_evals, self.size_sum = 0, 0
        assert sdis in SDIS
        self.sdis, self.max_fe = sdis, max_fe
        self.seen = set() if track else None             # distinct masks evaluated
        self.flips = []                                  # V rules: mean share of bits flipped per call
        self.oob = np.zeros(3)                           # coordinates below the box, above it, all

    def repair(self, X):
        """Bring out-of-box coordinates back; "clip" draws no random numbers."""
        lo, hi = X < self.lb, X > self.ub
        self.oob += (lo.sum(), hi.sum(), X.size)
        if self.sdis == "clip":
            return np.clip(X, self.lb, self.ub)
        w = self.ub - self.lb
        if self.sdis == "reflect":
            y = np.mod(X - self.lb, 2 * w)
            return np.where(lo | hi, self.lb + np.where(y > w, 2 * w - y, y), X)
        if self.sdis == "torus":
            return np.where(lo | hi, self.lb + np.mod(X - self.lb, w), X)
        return np.where(lo | hi, self.rng.uniform(self.lb, self.ub, X.shape), X)

    def decode(self, X, X_ref=None, M_ref=None):
        if self.thr is not None:
            return ((X >= self.thr) if self.enc.endswith("_ge") else (X > self.thr)).astype(np.uint8)
        if self.enc == "S":
            return (self.rng.random(X.shape) < 1.0 / (1.0 + np.exp(-X))).astype(np.uint8)
        if self.enc == "S01":
            return (self.rng.random(X.shape) < 1.0 / (1.0 + np.exp(-10.0 * (X - 0.5)))).astype(np.uint8)
        if self.enc in ("V", "Vabs"):
            if M_ref is None:
                return (self.rng.random(X.shape) < 0.5).astype(np.uint8)
            flip = self.rng.random(X.shape) < np.abs(np.tanh(X - X_ref if self.enc == "V" else X))
            self.flips.append(flip.mean())
            return np.where(flip, 1 - M_ref, M_ref).astype(np.uint8)
        raise ValueError(self.enc)

    def bits(self, M):
        """Evaluate optimiser-side masks. Returns fitness; records the best task-side mask."""
        stop = self.max_fe is not None and self.n_evals + len(M) > self.max_fe
        if stop:
            M = M[:self.max_fe - self.n_evals]
            if len(M) == 0:
                raise BudgetExhausted
        Mt = M if self.perm is None else M[:, self.perm]
        if self.z is not None:
            Mt = Mt ^ self.z
        fit = self.f(Mt)
        i = int(np.argmin(fit))
        if fit[i] < self.best_fit:
            self.best_fit, self.best_mask = float(fit[i]), Mt[i].copy()
        self.n_evals += len(fit)
        self.size_sum += int(Mt.sum())
        if self.seen is not None:
            self.seen.update(m.tobytes() for m in np.packbits(Mt, axis=1))
        if stop:
            raise BudgetExhausted
        return fit

    def __call__(self, X, X_ref=None, M_ref=None):
        M = self.decode(X, X_ref, M_ref)
        return self.bits(M), M

    def single(self, x):
        """Stateless scalar interface for external libraries (no V encoding)."""
        fit, _ = self(np.asarray(x, dtype=float)[None, :])
        return float(fit[0])
