"""Named binary variants from the feature-selection literature, written from the published equations.

bGWO1, bGWO2   Emary, Zawbaa and Hassanien 2016 (Neurocomputing 172). The article could not be opened;
               the equations are taken from the full restatement in Too et al. 2018, Computers 7(4):58,
               eqs 25-37. That text prints A1 in all three leader steps; each leader gets its own A here.
BHHO, QBHHO    Too, Abdullah and Mohd Saad 2019, Electronics 8(10):1130, eqs 1-19, Tables 1-2.
               Recommended by the authors: QBHHO with Q4.
BAOA           Xu et al. 2023, Soft Computing 27, eqs 1-14, Tables 2 and 13. In this paper bit 1 means
               "not selected"; the mask shown to the task is therefore 1 - bit.
               Recommended by the authors: BAOA_S1LF.

Details the papers do not state, and the reading used here (alternatives are run as sensitivity checks):
  BHHO   positions in the HHO equations are the binary vectors (eqs 18-19 complement X(t), so X is binary);
         lb, ub = 0, 1 (alternative -6, 6); the dive candidates Y and Z are binarised before they are
         compared with X (eqs 13, 16 need a fitness), and X is kept if neither is better.
  BAOA   y stays continuous and is clipped to [0, 1]; alternatives: y* is the binary vector (eq 7 read
         literally), and the box [-6, 6]. Levy exponent 1.5. The population is replaced every generation
         (for the S family this is immaterial, the update uses only the best solution).
All of them evaluate masks directly, so they run as native binary optimisers (encoding "bits").
"""
import math
import numpy as np
from .optimizers import _LEVY_BETA, _LEVY_SIGMA


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _u8(b):
    return b.astype(np.uint8)


def _leaders(fit, M, L, lf):
    """Best three found so far (bookkeeping of the released GWO code)."""
    for i in range(len(fit)):
        fi = fit[i]
        if fi < lf[0]:   lf[0] = fi; L[0] = M[i].copy()
        elif fi < lf[1]: lf[1] = fi; L[1] = M[i].copy()
        elif fi < lf[2]: lf[2] = fi; L[2] = M[i].copy()


def bgwo(ev, N, T, rng, model=1):
    D = ev.D
    X = _u8(rng.random((N, D)) < 0.5)
    fit = ev.bits(X)
    o = np.argsort(fit)
    L = [X[o[k]].copy() for k in range(3)]; lf = [fit[o[k]] for k in range(3)]
    for t in range(1, T):
        a = 2.0 - 2.0 * t / T
        Xf = X.astype(float)
        Y = []
        for Lk in L:
            A = 2 * a * rng.random((N, D)) - a
            C = 2 * rng.random((N, D))
            Dk = np.abs(C * Lk - Xf)
            if model == 1:                                # eqs 26-28: leader bit OR a random binary step
                bstep = _sig(10 * (A * Dk - 0.5)) >= rng.random((N, D))
                Y.append(_u8((Lk + bstep) >= 1))
            else:                                         # eqs 19-21
                Y.append(Lk - A * Dk)
        if model == 1:                                    # eq 35: uniform crossover of the three
            r = rng.random((N, D))
            X = np.where(r < 1 / 3, Y[0], np.where(r < 2 / 3, Y[1], Y[2])).astype(np.uint8)
        else:                                             # eqs 36-37
            X = _u8(_sig(10 * (sum(Y) / 3 - 0.5)) >= rng.random((N, D)))
        fit = ev.bits(X)
        _leaders(fit, X, L, lf)


_erf = np.vectorize(math.erf, otypes=[float])
TF = {
    "S1": lambda x: _sig(2 * x), "S2": _sig, "S3": lambda x: _sig(x / 2), "S4": lambda x: _sig(x / 3),
    "V1": lambda x: np.abs(_erf(math.sqrt(math.pi) / 2 * x)), "V2": lambda x: np.abs(np.tanh(x)),
    "V3": lambda x: np.abs(x / np.sqrt(1 + x ** 2)), "V4": lambda x: np.abs(2 / np.pi * np.arctan(np.pi / 2 * x)),
    "Q1": lambda x: np.minimum(np.abs(x) / 3, 1), "Q2": lambda x: np.minimum(np.abs(x) / 3, 1) ** 2,
    "Q3": lambda x: np.minimum(np.abs(x) / 3, 1) ** 3, "Q4": lambda x: np.sqrt(np.minimum(np.abs(x) / 3, 1)),
}                                                         # x_max = 6, symmetric in x as in their Figure 3


def bhho(ev, N, T, rng, tf="Q4", lb=0.0, ub=1.0):
    D, f = ev.D, TF[tf]

    def binarise(P, X):
        hit = rng.random(P.shape) < f(P)
        return _u8(hit) if tf[0] == "S" else np.where(hit, 1 - X, X).astype(np.uint8)

    X = _u8(rng.random((N, D)) < 0.5)
    fit = ev.bits(X)
    g = int(np.argmin(fit)); best, bf = X[g].copy(), fit[g]
    for t in range(1, T):
        Xf, b = X.astype(float), best.astype(float)
        E = 2 * (2 * rng.random((N, 1)) - 1) * (1 - t / T); aE = np.abs(E)
        q, r = rng.random((N, 1)), rng.random((N, 1))
        J = 2 * (1 - rng.random((N, 1)))
        Xm, Xk = Xf.mean(axis=0), Xf[rng.integers(0, N, N)]
        r1, r2, r3, r4 = (rng.random((N, 1)) for _ in range(4))
        explore = np.where(q >= 0.5, Xk - r1 * np.abs(Xk - 2 * r2 * Xf), (b - Xm) - r3 * (lb + r4 * (ub - lb)))
        soft = (b - Xf) - E * np.abs(J * b - Xf)
        hard = b - E * np.abs(b - Xf)
        P = np.where(aE >= 1, explore, np.where(aE >= 0.5, soft, hard))
        dive = ((aE < 1) & (r < 0.5)).ravel(); plain = ~dive
        Xn, fn = X.copy(), fit.copy()
        if plain.any():
            Xn[plain] = binarise(P[plain], X[plain]); fn[plain] = ev.bits(Xn[plain])
        if dive.any():
            Xd, fd = X[dive], fit[dive]
            base = np.where(aE[dive] >= 0.5, Xf[dive], Xm)
            Y = b - E[dive] * np.abs(J[dive] * b - base)
            u, v = rng.normal(0, _LEVY_SIGMA, Y.shape), rng.normal(0, 1, Y.shape)
            Z = Y + rng.random(Y.shape) * 0.01 * u / np.abs(v) ** (1 / _LEVY_BETA)
            My, Mz = binarise(Y, Xd), binarise(Z, Xd)
            fy, fz = ev.bits(My), ev.bits(Mz)
            ty = fy < fd; tz = ~ty & (fz < fd)
            Xn[dive] = np.where(ty[:, None], My, np.where(tz[:, None], Mz, Xd))
            fn[dive] = np.where(ty, fy, np.where(tz, fz, fd))
        X, fit = Xn, fn
        g = int(np.argmin(fit))
        if fit[g] < bf:
            best, bf = X[g].copy(), fit[g]


BAOA_TF = {"S1": _sig, "S2": lambda x: _sig(2 * x), "S3": lambda x: _sig(x / 2),
           "V1": TF["V3"], "V2": TF["V2"], "V3": TF["V4"]}


def baoa(ev, N, T, rng, tf="S1", levy=True, lb=0.0, ub=1.0, ybin=False, beta=5.0, k=0.5, mn=0.1, mx=9.0):
    D, f = ev.D, BAOA_TF[tf]
    y = rng.uniform(lb, ub, (N, D))
    B = _u8(rng.random((N, D)) < 0.5)                     # paper's bits: 1 = NOT selected
    if tf[0] == "S":
        B = _u8(rng.random((N, D)) >= f(y))
    fit = ev.bits(1 - B)
    g = int(np.argmin(fit)); bf = fit[g]
    best = (B[g].astype(float) if ybin else y[g].copy())
    scale = (ub - lb) * k + lb
    for t in range(1, T):
        mop = 1 - t ** (1 / beta) / T ** (1 / beta)
        moa = mn + t * (mx - mn) / T
        r1, r2, r3 = rng.random((N, D)), rng.random((N, D)), rng.random((N, D))
        explore = np.where(r2 < 0.5, best / (mop + 2.2204e-16) * scale, best * mop * scale)
        exploit = np.where(r3 < 0.5, best - mop * scale, best + mop * scale)
        y = np.where(r1 > moa, explore, exploit)
        if levy:
            S = rng.normal(0, _LEVY_SIGMA, y.shape) / np.abs(rng.normal(0, 1, y.shape)) ** (1 / _LEVY_BETA)
            y = y + rng.random(y.shape) * np.sign(rng.random(y.shape) - 0.5) * S
        y = np.clip(y, lb, ub)
        hit = rng.random((N, D)) < f(y)
        B = _u8(~hit) if tf[0] == "S" else np.where(hit, 1 - B, B).astype(np.uint8)
        fit = ev.bits(1 - B)
        g = int(np.argmin(fit))
        if fit[g] < bf:
            bf = fit[g]; best = (B[g].astype(float) if ybin else y[g].copy())


def _v(fn, **kw):
    def run(ev, N, T, rng):
        fn(ev, N, T, rng, **kw)
    return run


NAMED = {"bGWO1": _v(bgwo, model=1), "bGWO2": _v(bgwo, model=2)}
NAMED.update({("QBHHO-" if n[0] == "Q" else "BHHO-") + n: _v(bhho, tf=n) for n in TF})
NAMED.update({f"BAOA-{n}" + ("LF" if lf else ""): _v(baoa, tf=n, levy=lf) for n in BAOA_TF for lf in (False, True)})
# alternative readings of details the papers leave open
READINGS = {"QBHHO-Q4[-6,6]": _v(bhho, tf="Q4", lb=-6.0, ub=6.0), "BHHO-S1[-6,6]": _v(bhho, tf="S1", lb=-6.0, ub=6.0),
            "BHHO-V1[-6,6]": _v(bhho, tf="V1", lb=-6.0, ub=6.0),
            "BAOA-S1LF[ybin]": _v(baoa, ybin=True), "BAOA-S1LF[-6,6]": _v(baoa, lb=-6.0, ub=6.0),
            "BAOA-S1LF[-1,1]": _v(baoa, lb=-1.0, ub=1.0), "BAOA-S1LF[moa.2-1]": _v(baoa, mn=0.2, mx=1.0),
            "BAOA-S1[ybin]": _v(baoa, levy=False, ybin=True), "BAOA-S1[-6,6]": _v(baoa, levy=False, lb=-6.0, ub=6.0)}
VARIANTS = {**NAMED, **READINGS}
