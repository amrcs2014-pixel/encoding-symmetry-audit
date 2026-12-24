"""Checks of the audit code. Run: python -m pytest -q tests   (about a minute)
The update rules are compared with a second, scalar implementation written from the equations of the original
papers (one individual and one dimension at a time), fed with the same random numbers."""
import math, os, sys
import numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); os.chdir(os.path.join(os.path.dirname(__file__), ".."))
from scipy import stats
from sbias.core import Evaluator, BudgetExhausted, f0_factory, fs_factory, ENCODINGS
from sbias.optimizers import ALL, CONTINUOUS, BINARY
from sbias.runner import run_config
from sbias.stats import holm
from encoding_audit import RandomisedEncoding


class Tape:
    """Random source that records what an optimiser draws."""
    def __init__(self, seed): self.r = np.random.default_rng(seed); self.log = []
    def _k(self, x): self.log.append(np.array(x)); return x
    def random(self, *a): return self._k(self.r.random(*a))
    def uniform(self, *a): return self._k(self.r.uniform(*a))
    def integers(self, *a): return self._k(self.r.integers(*a))
    def normal(self, *a): return self._k(self.r.normal(*a))


class Rec(Evaluator):
    """Evaluator that keeps every population handed to it."""
    def __init__(self, *a, **k): super().__init__(*a, **k); self.pops, self.fits = [], []
    def __call__(self, X, Xr=None, Mr=None):
        f, M = super().__call__(X, Xr, Mr); self.pops.append(X.copy()); self.fits.append(f.copy()); return f, M


def trace(algo, N=6, D=7, T=4, enc="thr01"):
    t = Tape(3); ev = Rec(f0_factory(5), D, enc, np.random.default_rng(1))
    ALL[algo](ev, N, T, t)
    return t.log, ev, N, D, T


clip = lambda x, ev: min(max(x, ev.lb), ev.ub)


def test_pso_equations():
    L, ev, N, D, T = trace("PSO")
    X = L[0]; V = np.zeros((N, D)); P = X.copy(); pf = ev.fits[0].copy(); k = 1
    for t in range(1, T):
        g = P[int(np.argmin(pf))].copy(); r1, r2 = L[k], L[k + 1]; k += 2; Xn = X.copy()
        for i in range(N):
            for j in range(D):
                V[i, j] = 0.7298 * V[i, j] + 1.49618 * r1[i, j] * (P[i, j] - X[i, j]) + 1.49618 * r2[i, j] * (g[j] - X[i, j])
                Xn[i, j] = clip(X[i, j] + V[i, j], ev)
        X = Xn; assert np.allclose(X, ev.pops[t])
        for i in range(N):
            if ev.fits[t][i] < pf[i]: pf[i] = ev.fits[t][i]; P[i] = X[i]


def test_gwo_equations():
    L, ev, N, D, T = trace("GWO")
    X = L[0]; hist = [(f, tuple(x)) for f, x in zip(ev.fits[0], X)]; k = 1
    lead = [np.array(x) for _, x in sorted(hist)[:3]]
    a = 2 - 2 * 1 / T; Xn = np.zeros((N, D))                 # first move: leaders are the best three of the start
    for i in range(N):
        for j in range(D):
            s = 0
            for m in range(3):
                A, C = 2 * a * L[k + 2 * m][i, j] - a, 2 * L[k + 2 * m + 1][i, j]
                s += lead[m][j] - A * abs(C * lead[m][j] - X[i, j])
            Xn[i, j] = clip(s / 3, ev)
    assert np.allclose(Xn, ev.pops[1])


def test_sca_equations():
    L, ev, N, D, T = trace("SCA")
    X, bf = L[0], ev.fits[0].min(); best = L[0][int(np.argmin(ev.fits[0]))].copy(); k = 1
    for t in range(1, T):
        r1 = 2 - t * 2 / T; r2, r3, r4 = L[k] * 2 * math.pi, L[k + 1] * 2, L[k + 2]; k += 3; Xn = X.copy()
        for i in range(N):
            for j in range(D):
                h = math.sin(r2[i, j]) if r4[i, j] < .5 else math.cos(r2[i, j])
                Xn[i, j] = clip(X[i, j] + r1 * h * abs(r3[i, j] * best[j] - X[i, j]), ev)
        X = Xn; assert np.allclose(X, ev.pops[t])
        if ev.fits[t].min() < bf: bf = ev.fits[t].min(); best = X[int(np.argmin(ev.fits[t]))].copy()


def test_woa_equations():
    L, ev, N, D, T = trace("WOA")
    X, bf = L[0], ev.fits[0].min(); best = L[0][int(np.argmin(ev.fits[0]))].copy(); k = 1
    for t in range(1, T):
        a, a2 = 2 - 2 * t / T, -1 - t / T; rA, rC, p, rl, idx = L[k:k + 5]; k += 5; Xn = X.copy()
        for i in range(N):
            A, C, l = 2 * a * rA[i, 0] - a, 2 * rC[i, 0], (a2 - 1) * rl[i, 0] + 1
            for j in range(D):
                if p[i, 0] >= .5: v = abs(best[j] - X[i, j]) * math.exp(l) * math.cos(2 * math.pi * l) + best[j]
                elif abs(A) < 1: v = best[j] - A * abs(C * best[j] - X[i, j])
                else: xr = X[idx[i, j], j]; v = xr - A * abs(C * xr - X[i, j])
                Xn[i, j] = clip(v, ev)
        X = Xn; assert np.allclose(X, ev.pops[t])
        if ev.fits[t].min() < bf: bf = ev.fits[t].min(); best = X[int(np.argmin(ev.fits[t]))].copy()


def test_aoa_equations():
    L, ev, N, D, T = trace("AOA")
    X, fit = L[0].copy(), ev.fits[0].copy(); k = 1; best = X[int(np.argmin(fit))].copy(); bf = fit.min()
    for t in range(1, T):
        mop, moa = 1 - t ** .2 / T ** .2, .2 + t * .8 / T; r1, r2, r3 = L[k:k + 3]; k += 3; U = X.copy()
        for i in range(N):
            for j in range(D):
                s = (ev.ub - ev.lb) * .499 + ev.lb
                if r1[i, j] > moa: v = best[j] / (mop + 2.2204e-16) * s if r2[i, j] < .5 else best[j] * mop * s
                else: v = best[j] - mop * s if r3[i, j] < .5 else best[j] + mop * s
                U[i, j] = clip(v, ev)
        assert np.allclose(U, ev.pops[t])
        for i in range(N):
            if ev.fits[t][i] < fit[i]: X[i], fit[i] = U[i], ev.fits[t][i]
        if fit.min() < bf: bf = fit.min(); best = X[int(np.argmin(fit))].copy()


def test_de_equations():
    L, ev, N, D, T = trace("DE")
    X = L[0]; K, rc, jr = L[1].copy(), L[2], L[3]; np.fill_diagonal(K, 2.)
    for i in range(N):
        a, b, c = np.argpartition(K, 3, axis=1)[i, :3]; assert len({i, a, b, c}) == 4
        for j in range(D):
            v = X[a, j] + .5 * (X[b, j] - X[c, j]) if rc[i, j] < .9 or j == jr[i] else X[i, j]
            assert abs(clip(v, ev) - ev.pops[1][i, j]) < 1e-12


def test_hho_equations():
    """First generation, every phase of the original article (eqs 1-13)."""
    seen = set()
    for seed in range(12):
        N, D, T = 8, 5, 10; t = Tape(seed); ev = Rec(f0_factory(seed), D, "thr_sym", np.random.default_rng(1)); ALL["HHO"](ev, N, T, t)
        L = t.log; X, f0 = L[0], ev.fits[0]; best = X[int(np.argmin(f0))]; Xm = X.mean(0)
        rE, q, r, rJ, idx, a1, a2, b1, b2 = L[1:10]; plain, dives = [], []
        for i in range(N):
            E = 2 * (2 * rE[i, 0] - 1) * (1 - 1 / T); J = 2 * (1 - rJ[i, 0]); row = []
            for j in range(D):
                x, b = X[i, j], best[j]
                if abs(E) >= 1: v = X[idx[i], j] - a1[i, 0] * abs(X[idx[i], j] - 2 * a2[i, 0] * x) if q[i, 0] < .5 else (b - Xm[j]) - b1[i, 0] * (ev.lb + b2[i, 0] * (ev.ub - ev.lb)); ph = "explore"
                elif r[i, 0] >= .5 and abs(E) >= .5: v = (b - x) - E * abs(J * b - x); ph = "soft"
                elif r[i, 0] >= .5: v = b - E * abs(b - x); ph = "hard"
                else: v = b - E * abs(J * b - (x if abs(E) >= .5 else Xm[j])); ph = "dive"
                row.append(clip(v, ev))
            seen.add(ph); (dives if ph == "dive" else plain).append(row)
        pops = ev.pops[1:]
        if plain: assert np.allclose(plain, pops.pop(0))
        if dives: assert np.allclose(dives, pops.pop(0))
    assert seen == {"explore", "soft", "hard", "dive"}


@pytest.mark.parametrize("algo", list(CONTINUOUS) + ["GA", "BPSO", "RS"])
def test_published_numbers_reproduce(algo):
    """The stored atlas must come out again, run by run."""
    enc = "bits" if algo in BINARY else "thr01"
    z = np.load("results/stage1_atlas_sizes.npz")[f"main|{algo}|{enc}|50|30|100"]
    if algo == "DE":      # the atlas ran under another NumPy release whose argpartition orders the three parents differently
        assert stats.ks_2samp(run_config(algo, enc, 50, 30, 100, 300)["sizes"], z).pvalue > .01; return
    assert (run_config(algo, enc, 50, 30, 100, 15)["sizes"] == z[:15]).all()


def test_group_action_round_trip():
    for mode in ("standard", "flipped", "shuffled", "randomised"):
        e = RandomisedEncoding(50, mode, seed=1); m = np.random.default_rng(0).integers(0, 2, (20, 50)).astype(np.uint8)
        assert (e.to_optimiser(e.to_task(m)) == m).all()


def test_landscape_fixed_and_uniform():
    M = np.random.default_rng(0).integers(0, 2, (20000, 60)).astype(np.uint8); f = f0_factory(9); a = f(M)
    assert (a == f(M)).all() and stats.kstest(a, "uniform").pvalue > 1e-3 and not (a == f0_factory(10)(M)).any()
    assert abs(np.corrcoef(a, M.sum(1))[0, 1]) < .03


def test_randomised_wrapper_is_uniform_for_any_optimiser():
    r = run_config("AOA", "thr01", 50, 30, 100, 300, gmode="rand")["sizes"]
    assert stats.binomtest(int(r.sum()), 300 * 50, .5).pvalue > 1e-3


def test_synthetic_optimum():
    rel = np.array([0, 2]); f = fs_factory(rel, 6); M = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(np.uint8); v = f(M)
    assert (np.flatnonzero(M[v.argmin()]) == rel).all() and (v == v.min()).sum() == 1


@pytest.mark.parametrize("sdis", ["clip", "reflect", "random", "torus"])
def test_boundary_rules(sdis):
    ev = Evaluator(None, 4, "thr_neg", np.random.default_rng(0), sdis=sdis); X = np.random.default_rng(1).normal(0, 3, (500, 4)); Y = ev.repair(X)
    ok = (X >= -1) & (X <= 0); assert (Y[ok] == X[ok]).all() and (Y >= -1).all() and (Y <= 0).all()
    one = lambda x: float(ev.repair(np.array([[x]]))[0, 0])
    if sdis == "reflect": assert abs(one(.3) + .3) < 1e-12 and abs(one(-1.2) + .8) < 1e-12
    if sdis == "torus": assert abs(one(.3) + .7) < 1e-12


def test_budget_cap():
    r = run_config("HHO", "thr01", 20, 30, 100, 5, max_fe=3000); assert (r["evals"] == 3000).all()


def test_holm():
    assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])


def test_wrapper_classifier_matches_sklearn():
    sys.argv = sys.argv[:1]
    import run_stage2_ids as s
    from sklearn.neighbors import KNeighborsClassifier
    f, err, z, D, C = s.make_task("unsw", 0, .01); rng = np.random.default_rng(0)
    for _ in range(5):
        m = rng.integers(0, 2, D).astype(np.uint8); b = m.astype(bool)
        p = KNeighborsClassifier(5, algorithm="brute").fit(z["Xtr"][:, b], z["ytr"]).predict(z["Xva"][:, b])
        assert abs((p != z["yva"]).mean() - err(m[None])[0]) <= .01            # distance ties may be broken differently
    assert err(np.zeros((1, D), np.uint8))[0] == 1.0                            # an empty mask gets the worst error


def test_splits_disjoint_and_standardised():
    from prepare_stage2_data import split
    y = np.random.default_rng(0).integers(0, 3, 20000); s = split(y, 0, "unsw"); a = [set(v) for v in s.values()]
    assert not (a[0] & a[1] or a[0] & a[2] or a[1] & a[2])
    z = np.load("data/prepared/unsw_seed00.npz"); assert abs(z["Xtr"].mean(0)).max() < 1e-3 and abs(z["Xtr"].std(0) - 1).max() < 1e-2


def test_knn_matches_brute_force_with_large_outliers():
    """the expansion |a|^2+|b|^2-2ab in single precision fails this test"""
    from sbias.knn import predict
    rng = np.random.default_rng(0); X = rng.normal(size=(300, 12)).astype(np.float32); Q = rng.normal(size=(200, 12)).astype(np.float32); y = rng.integers(0, 4, 300)
    X[:150, 0] = 3e4; Q[:100, 0] = 3e4                   # a standardised column with far outliers
    d = ((Q[:, None].astype(float) - X[None].astype(float)) ** 2).sum(2); nn = np.argsort(d, axis=1, kind="stable")[:, :5]
    ref = np.array([np.bincount(y[i], minlength=4).argmax() for i in nn])
    assert (predict(X, y, Q, 4) == ref).all() and (predict(X, y, Q, 4, dtype=np.float32) == ref).mean() > .99
    e = (Q ** 2).sum(1)[:, None] + (X ** 2).sum(1) - 2 * Q @ X.T; bad = np.argsort(e, axis=1, kind="stable")[:, :5]
    assert (np.array([np.bincount(y[i], minlength=4).argmax() for i in bad]) != ref).any()
