"""Vectorised implementations of the audited optimisers, written from the original papers and,
where the paper and the authors' released code differ, following the released code (noted inline).
They are NOT third-party reference code; `mealpy_adapter.py` runs the same audit on MEALPY.

Every continuous optimiser has the signature run(ev, N, T, rng): N individuals, T generations
(the initial population counts as generation 0). Out-of-box coordinates go through
ev.repair, which clips to [ev.lb, ev.ub] unless another rule is asked for (see core.SDIS).
"""
import math
import numpy as np


def _init(ev, N, rng):
    X = rng.uniform(ev.lb, ev.ub, (N, ev.D))
    fit, M = ev(X)
    return X, fit, M


def pso(ev, N, T, rng, w=0.7298, c=1.49618):
    """Global-best PSO with constriction-equivalent coefficients (Clerc and Kennedy 2002)."""
    X, fit, M = _init(ev, N, rng)
    V = np.zeros_like(X)
    P, pf = X.copy(), fit.copy()
    g = int(np.argmin(pf)); G, gf = P[g].copy(), pf[g]
    for t in range(1, T):
        V = w * V + c * rng.random(X.shape) * (P - X) + c * rng.random(X.shape) * (G - X)
        Xn = ev.repair(X + V)
        fit, M = ev(Xn, X, M); X = Xn
        b = fit < pf
        P[b], pf[b] = X[b], fit[b]
        g = int(np.argmin(pf))
        if pf[g] < gf:
            G, gf = P[g].copy(), pf[g]


def de(ev, N, T, rng, F=0.5, CR=0.9):
    """DE/rand/1/bin (Storn and Price 1997)."""
    X, fit, M = _init(ev, N, rng)
    D = ev.D
    for t in range(1, T):
        K = rng.random((N, N)); np.fill_diagonal(K, 2.0)
        idx = np.argpartition(K, 3, axis=1)[:, :3]
        mut = X[idx[:, 0]] + F * (X[idx[:, 1]] - X[idx[:, 2]])
        cross = rng.random((N, D)) < CR
        cross[np.arange(N), rng.integers(0, D, N)] = True
        U = ev.repair(np.where(cross, mut, X))
        fu, Mu = ev(U, X, M)
        s = fu <= fit
        X[s], fit[s], M[s] = U[s], fu[s], Mu[s]


def gwo(ev, N, T, rng, greedy=False):
    """Grey wolf optimiser (Mirjalili et al. 2014); leader bookkeeping as in the released code.
    greedy=True is the ablation: a wolf moves only if the new position is better, and the leaders
    are the best three of the current population (as in MEALPY's OriginalGWO)."""
    X, fit, M = _init(ev, N, rng)
    o = np.argsort(fit)
    L = [X[o[k]].copy() for k in range(3)]
    lf = [fit[o[k]] for k in range(3)]
    for t in range(1, T):
        a = 2.0 - 2.0 * t / T
        Xn = np.zeros_like(X)
        for Lk in L:
            A = 2 * a * rng.random(X.shape) - a
            C = 2 * rng.random(X.shape)
            Xn += Lk - A * np.abs(C * Lk - X)
        Xn = ev.repair(Xn / 3.0)
        fn, Mn = ev(Xn, X, M)
        if greedy:
            s = fn < fit
            X[s], fit[s], M[s] = Xn[s], fn[s], Mn[s]
            o = np.argsort(fit)
            L = [X[o[k]].copy() for k in range(3)]
            continue
        X, fit, M = Xn, fn, Mn
        for i in range(N):
            fi = fit[i]
            if fi < lf[0]:   lf[0] = fi; L[0] = X[i].copy()
            elif fi < lf[1]: lf[1] = fi; L[1] = X[i].copy()
            elif fi < lf[2]: lf[2] = fi; L[2] = X[i].copy()


def woa(ev, N, T, rng, greedy=False, perdim="none"):
    """Whale optimisation algorithm (Mirjalili and Lewis 2016). As in the released code, A, C, p, l
    are one scalar per whale and the random whale is redrawn per dimension. The released code
    updates whales in place one after another; here the whole population moves at once.
    Ablations: greedy=True keeps a whale unless its new position is better. perdim="AC" draws A and
    C per dimension; perdim="all" also draws p and l per dimension."""
    X, fit, M = _init(ev, N, rng)
    D = ev.D
    g = int(np.argmin(fit)); best, bf = X[g].copy(), fit[g]
    cols = np.arange(D)
    for t in range(1, T):
        a = 2.0 - 2.0 * t / T
        a2 = -1.0 - t / T
        sAC = (N, D) if perdim in ("AC", "all") else (N, 1)
        sPL = (N, D) if perdim == "all" else (N, 1)
        A = 2 * a * rng.random(sAC) - a
        C = 2 * rng.random(sAC)
        p = rng.random(sPL)
        l = (a2 - 1) * rng.random(sPL) + 1
        Xr = X[rng.integers(0, N, (N, D)), cols]
        enc = best - A * np.abs(C * best - X)
        exp = Xr - A * np.abs(C * Xr - X)
        spi = np.abs(best - X) * np.exp(l) * np.cos(2 * np.pi * l) + best
        Xn = ev.repair(np.where(p < 0.5, np.where(np.abs(A) < 1, enc, exp), spi))
        fn, Mn = ev(Xn, X, M)
        if greedy:
            s = fn < fit
            X[s], fit[s], M[s] = Xn[s], fn[s], Mn[s]
        else:
            X, fit, M = Xn, fn, Mn
        g = int(np.argmin(fit))
        if fit[g] < bf:
            best, bf = X[g].copy(), fit[g]


def sca(ev, N, T, rng, a=2.0, greedy=False):
    """Sine cosine algorithm (Mirjalili 2016). greedy=True is the ablation: a position is replaced
    only if the new one is better (as in MEALPY's OriginalSCA)."""
    X, fit, M = _init(ev, N, rng)
    g = int(np.argmin(fit)); best, bf = X[g].copy(), fit[g]
    for t in range(1, T):
        r1 = a - t * (a / T)
        r2 = 2 * np.pi * rng.random(X.shape)
        r3 = 2 * rng.random(X.shape)
        r4 = rng.random(X.shape)
        dist = np.abs(r3 * best - X)
        Xn = ev.repair(np.where(r4 < 0.5, X + r1 * np.sin(r2) * dist, X + r1 * np.cos(r2) * dist))
        fn, Mn = ev(Xn, X, M)
        if greedy:
            s = fn < fit
            X[s], fit[s], M[s] = Xn[s], fn[s], Mn[s]
        else:
            X, fit, M = Xn, fn, Mn
        g = int(np.argmin(fit))
        if fit[g] < bf:
            best, bf = X[g].copy(), fit[g]


_LEVY_BETA = 1.5
_LEVY_SIGMA = (math.gamma(1 + _LEVY_BETA) * math.sin(math.pi * _LEVY_BETA / 2)
               / (math.gamma((1 + _LEVY_BETA) / 2) * _LEVY_BETA * 2 ** ((_LEVY_BETA - 1) / 2))) ** (1 / _LEVY_BETA)


def hho(ev, N, T, rng, perdim=False, exsign=False):
    """Harris hawks optimisation (Heidari et al. 2019). Levy step scaled by 0.01 as in the paper.
    Both dive candidates (Y, Z) are evaluated for every diving hawk, so a generation can use up
    to 2N evaluations, as in the released code.
    perdim=True is the ablation: the phase of each hawk is still chosen by one scalar energy, but
    the energy, jump strength and exploration coefficients used inside the update formulas are
    redrawn for every dimension.
    exsign=True is the ablation of the first exploration rule, Xr - r1 |Xr - 2 r2 X|, whose step is never
    positive: the step gets a random sign per hawk, so the rule no longer prefers low coordinates."""
    X, fit, M = _init(ev, N, rng)
    D = ev.D
    g = int(np.argmin(fit)); best, bf = X[g].copy(), fit[g]
    for t in range(1, T):
        sh = (N, D) if perdim else (N, 1)
        E = 2 * (2 * rng.random((N, 1)) - 1) * (1 - t / T)
        aE = np.abs(E)                                   # scalar energy picks the phase
        if perdim:
            E = 2 * (2 * rng.random(sh) - 1) * (1 - t / T)
        q, r = rng.random((N, 1)), rng.random((N, 1))
        J = 2 * (1 - rng.random(sh))
        Xm = X.mean(axis=0)
        Xr = X[rng.integers(0, N, N)]
        ex1 = Xr - rng.random(sh) * np.abs(Xr - 2 * rng.random(sh) * X)
        if exsign:
            ex1 = np.where(rng.random((N, 1)) < 0.5, ex1, 2 * Xr - ex1)
        ex2 = (best - Xm) - rng.random(sh) * (ev.lb + rng.random(sh) * (ev.ub - ev.lb))
        explore = np.where(q < 0.5, ex1, ex2)
        soft = (best - X) - E * np.abs(J * best - X)
        hard = best - E * np.abs(best - X)
        Xn = np.where(aE >= 1, explore, np.where(aE >= 0.5, soft, hard))
        dive = ((aE < 1) & (r < 0.5)).ravel()
        plain = ~dive
        Xn = ev.repair(Xn)
        if plain.any():
            fp, Mp = ev(Xn[plain], X[plain], M[plain])
        if dive.any():
            Xd, Md, fd = X[dive], M[dive], fit[dive]
            Ed, Jd = E[dive], J[dive]
            base = np.where(aE[dive] >= 0.5, Xd, Xm)
            Y = ev.repair(best - Ed * np.abs(Jd * best - base))
            u = rng.normal(0, _LEVY_SIGMA, Y.shape); v = rng.normal(0, 1, Y.shape)
            Z = ev.repair(Y + rng.random(Y.shape) * 0.01 * u / np.abs(v) ** (1 / _LEVY_BETA))
            fy, My = ev(Y, Xd, Md)
            fz, Mz = ev(Z, Xd, Md)
            ty = fy < fd
            tz = (~ty) & (fz < fd)
            Xd = np.where(ty[:, None], Y, np.where(tz[:, None], Z, Xd))
            Md = np.where(ty[:, None], My, np.where(tz[:, None], Mz, Md))
            fd = np.where(ty, fy, np.where(tz, fz, fd))
            X[dive], M[dive], fit[dive] = Xd, Md, fd
        if plain.any():
            X[plain], M[plain], fit[plain] = Xn[plain], Mp, fp
        g = int(np.argmin(fit))
        if fit[g] < bf:
            best, bf = X[g].copy(), fit[g]


def aoa(ev, N, T, rng, alpha=5.0, mu=0.499, moa_min=0.2, moa_max=1.0):
    """Arithmetic optimisation algorithm (Abualigah et al. 2021), with the greedy replacement of
    the released code."""
    X, fit, M = _init(ev, N, rng)
    g = int(np.argmin(fit)); best, bf = X[g].copy(), fit[g]
    scale = (ev.ub - ev.lb) * mu + ev.lb
    eps = 2.2204e-16
    for t in range(1, T):
        mop = 1 - t ** (1 / alpha) / T ** (1 / alpha)
        moa = moa_min + t * (moa_max - moa_min) / T
        r1, r2, r3 = rng.random(X.shape), rng.random(X.shape), rng.random(X.shape)
        explore = np.where(r2 < 0.5, best / (mop + eps) * scale, best * mop * scale)
        exploit = np.where(r3 < 0.5, best - mop * scale, best + mop * scale)
        U = ev.repair(np.where(r1 > moa, explore, exploit))
        fu, Mu = ev(U, X, M)
        s = fu < fit
        X[s], fit[s], M[s] = U[s], fu[s], Mu[s]
        g = int(np.argmin(fit))
        if fit[g] < bf:
            best, bf = X[g].copy(), fit[g]


# ---------------------------------------------------------------- native binary optimisers

def _ga(ev, N, T, rng, one_point):
    D = ev.D
    P = (rng.random((N, D)) < 0.5).astype(np.uint8)
    fit = ev.bits(P)
    for t in range(1, T):
        e = int(np.argmin(fit))

        def tour():
            i = rng.integers(0, N, N - 1); j = rng.integers(0, N, N - 1)
            return P[np.where(fit[i] < fit[j], i, j)]
        p1, p2 = tour(), tour()
        if one_point:
            take1 = np.arange(D)[None, :] < rng.integers(1, D, (N - 1, 1))
        else:
            take1 = rng.random((N - 1, D)) < 0.5
        C = np.where(take1, p1, p2)
        C = np.where(rng.random((N - 1, D)) < 1.0 / D, 1 - C, C).astype(np.uint8)
        cfit = ev.bits(C)
        P = np.vstack([P[e][None, :], C]); fit = np.concatenate([[fit[e]], cfit])


def ga(ev, N, T, rng):
    """Generational GA: binary tournament, uniform crossover, 1/D bit-flip mutation, one elite."""
    _ga(ev, N, T, rng, one_point=False)


def ga_1pt(ev, N, T, rng):
    """Same GA with one-point crossover (unbiased under bit flips, not under position permutations)."""
    _ga(ev, N, T, rng, one_point=True)


def bpso(ev, N, T, rng):
    """Binary PSO (Kennedy and Eberhart 1997), velocity limit 6."""
    D = ev.D
    X = (rng.random((N, D)) < 0.5).astype(np.uint8)
    V = np.zeros((N, D))
    fit = ev.bits(X); P, pf = X.copy(), fit.copy()
    g = int(np.argmin(pf)); G, gf = P[g].copy(), pf[g]
    for t in range(1, T):
        Xf = X.astype(float)
        V = np.clip(V + 2 * rng.random((N, D)) * (P - Xf) + 2 * rng.random((N, D)) * (G - Xf), -6, 6)
        X = (rng.random((N, D)) < 1.0 / (1.0 + np.exp(-V))).astype(np.uint8)
        fit = ev.bits(X)
        b = fit < pf
        P[b], pf[b] = X[b], fit[b]
        g = int(np.argmin(pf))
        if pf[g] < gf:
            G, gf = P[g].copy(), pf[g]


def _rs(p):
    def run(ev, N, T, rng):
        for t in range(T):
            ev.bits((rng.random((N, ev.D)) < p).astype(np.uint8))
    return run


def _v(fn, **kw):
    def run(ev, N, T, rng):
        fn(ev, N, T, rng, **kw)
    return run


CONTINUOUS = {"PSO": pso, "DE": de, "GWO": gwo, "WOA": woa, "SCA": sca, "HHO": hho, "AOA": aoa}
ABLATIONS = {"SCA-greedy": _v(sca, greedy=True), "GWO-greedy": _v(gwo, greedy=True),
             "WOA-greedy": _v(woa, greedy=True), "WOA-pdAC": _v(woa, perdim="AC"), "WOA-pd": _v(woa, perdim="all"),
             "WOA-pd-greedy": _v(woa, perdim="all", greedy=True),
             "HHO-pd": _v(hho, perdim=True), "HHO-exsign": _v(hho, exsign=True), "AOA-mu50": _v(aoa, mu=0.5)}
BINARY = {"RS": _rs(0.5), "GA": ga, "GA-1pt": ga_1pt, "BPSO": bpso,
          "RS-p25": _rs(0.25), "RS-p12": _rs(0.125), "RS-p75": _rs(0.75), "RS-p88": _rs(0.875)}
ALL = {**CONTINUOUS, **ABLATIONS, **BINARY}
