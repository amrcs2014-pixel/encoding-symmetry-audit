"""Pilot for the proposal "structural (operator-induced) cardinality bias in binary feature selection".
Own minimal implementations of standard update rules; NOT validated against reference code.
Pilot 1: fitness-free landscape (fixed random value per mask), as in the f0 test of structural bias.
Pilot 2: encoding-flip test on a synthetic, saturated feature-selection objective.
"""
import numpy as np, hashlib, csv, time
from scipy.stats import binom

D, N, T, R = 40, 20, 50, 200          # features, population, iterations, independent runs
BOUNDS = {"thr": (0.0, 1.0), "thr_flip": (0.0, 1.0), "S": (-6.0, 6.0), "V": (-6.0, 6.0)}

def f0_factory(seed):
    key = int(seed).to_bytes(8, "little")
    def f(mask):                       # fixed random value in [0,1) for every mask; no structure
        h = hashlib.blake2b(np.packbits(mask).tobytes(), digest_size=8, key=key).digest()
        return int.from_bytes(h, "little") / 2.0**64
    return f

def fs_factory(rng, k=5):
    rel = rng.choice(D, size=k, replace=False)   # k relevant features, random positions
    def f(mask):                       # mask: 1 = feature selected
        missing = k - int(mask[rel].sum())
        err = 0.02 + 0.10 * missing / k          # saturated: any superset of rel has the same error
        return 0.99 * err + 0.01 * mask.sum() / D
    return f, rel

def decode(X, enc, rng, prev_mask=None, X_old=None):
    if enc == "thr":      return (X > 0.5).astype(np.uint8)
    if enc == "thr_flip": return (X <= 0.5).astype(np.uint8)   # same optimiser, 0/1 meaning swapped
    if enc == "S":        return (rng.random(X.shape) < 1.0 / (1.0 + np.exp(-X))).astype(np.uint8)
    if enc == "V":
        if prev_mask is None: return (rng.random(X.shape) < 0.5).astype(np.uint8)
        flip = rng.random(X.shape) < np.abs(np.tanh(X - X_old))
        return np.where(flip, 1 - prev_mask, prev_mask).astype(np.uint8)
    raise ValueError(enc)

def gwo_step(X, st, t, rng, lb, ub):
    a = 2.0 - 2.0 * t / T
    Xn = np.zeros_like(X)
    for L in (st["alpha"], st["beta"], st["delta"]):
        A = 2 * a * rng.random(X.shape) - a
        C = 2 * rng.random(X.shape)
        Xn += L - A * np.abs(C * L - X)
    return np.clip(Xn / 3.0, lb, ub)

def woa_step(X, st, t, rng, lb, ub):
    a = 2.0 - 2.0 * t / T
    n = X.shape[0]
    A = 2 * a * rng.random((n, 1)) - a
    C = 2 * rng.random((n, 1))
    p = rng.random((n, 1)); l = rng.uniform(-1, 1, (n, 1))
    best = st["best"]; Xrand = X[rng.integers(0, n, n)]
    X_enc = best - A * np.abs(C * best - X)
    X_exp = Xrand - A * np.abs(C * Xrand - X)
    X_spi = np.abs(best - X) * np.exp(l) * np.cos(2 * np.pi * l) + best
    return np.clip(np.where(p < 0.5, np.where(np.abs(A) < 1, X_enc, X_exp), X_spi), lb, ub)

def sca_step(X, st, t, rng, lb, ub):
    r1 = 2.0 - t * (2.0 / T)
    r2 = 2 * np.pi * rng.random(X.shape); r3 = 2 * rng.random(X.shape); r4 = rng.random(X.shape)
    dist = np.abs(r3 * st["best"] - X)
    return np.clip(np.where(r4 < 0.5, X + r1 * np.sin(r2) * dist, X + r1 * np.cos(r2) * dist), lb, ub)

def pso_step(X, st, t, rng, lb, ub):
    w, c = 0.7298, 1.49618
    st["V"] = w * st["V"] + c * rng.random(X.shape) * (st["pbest"] - X) + c * rng.random(X.shape) * (st["best"] - X)
    return np.clip(X + st["V"], lb, ub)

STEP = {"GWO": gwo_step, "WOA": woa_step, "SCA": sca_step, "PSO": pso_step}

def run_cont(algo, enc, f, rng):
    lb, ub = BOUNDS[enc]
    X = rng.uniform(lb, ub, (N, D))
    M = decode(X, enc, rng)
    fit = np.array([f(m) for m in M])
    o = np.argsort(fit)
    st = dict(best=X[o[0]].copy(), best_fit=fit[o[0]], best_mask=M[o[0]].copy(),
              alpha=X[o[0]].copy(), beta=X[o[1]].copy(), delta=X[o[2]].copy(),
              fa=fit[o[0]], fb=fit[o[1]], fd=fit[o[2]],
              pbest=X.copy(), pfit=fit.copy(), V=np.zeros_like(X))
    for t in range(1, T):
        Xn = STEP[algo](X, st, t, rng, lb, ub)
        M = decode(Xn, enc, rng, prev_mask=M, X_old=X)
        X = Xn
        fit = np.array([f(m) for m in M])
        for i in range(N):
            fi = fit[i]
            if fi < st["best_fit"]:
                st["best_fit"] = fi; st["best"] = X[i].copy(); st["best_mask"] = M[i].copy()
            if fi < st["fa"]:   st["fa"] = fi; st["alpha"] = X[i].copy()
            elif fi < st["fb"]: st["fb"] = fi; st["beta"] = X[i].copy()
            elif fi < st["fd"]: st["fd"] = fi; st["delta"] = X[i].copy()
        better = fit < st["pfit"]
        st["pbest"][better] = X[better]; st["pfit"][better] = fit[better]
    return st["best_mask"], st["best_fit"], M.sum(axis=1).mean()

def run_bpso(f, rng, flip=False):
    g_of = (lambda m: 1 - m) if flip else (lambda m: m)       # flip: bits mean "dropped"
    X = (rng.random((N, D)) < 0.5).astype(np.uint8); V = np.zeros((N, D))
    fit = np.array([f(g_of(m)) for m in X]); pbest = X.copy(); pfit = fit.copy()
    g = int(np.argmin(fit)); gbest = X[g].copy(); gfit = fit[g]
    for t in range(1, T):
        Xf = X.astype(float)
        V = np.clip(V + 2 * rng.random((N, D)) * (pbest - Xf) + 2 * rng.random((N, D)) * (gbest - Xf), -6, 6)
        X = (rng.random((N, D)) < 1.0 / (1.0 + np.exp(-V))).astype(np.uint8)
        fit = np.array([f(g_of(m)) for m in X])
        better = fit < pfit; pbest[better] = X[better]; pfit[better] = fit[better]
        g = int(np.argmin(pfit))
        if pfit[g] < gfit: gfit = pfit[g]; gbest = pbest[g].copy()
    return g_of(gbest), gfit, g_of(X).sum(axis=1).mean()

def run_ga(f, rng, flip=False):
    g_of = (lambda m: 1 - m) if flip else (lambda m: m)
    P = (rng.random((N, D)) < 0.5).astype(np.uint8)
    fit = np.array([f(g_of(m)) for m in P])
    for t in range(1, T):
        e = int(np.argmin(fit))
        def tour():
            i = rng.integers(0, N, N - 1); j = rng.integers(0, N, N - 1)
            return P[np.where(fit[i] < fit[j], i, j)]
        p1, p2 = tour(), tour()
        C = np.where(rng.random((N - 1, D)) < 0.5, p1, p2)          # uniform crossover
        C = np.where(rng.random((N - 1, D)) < 1.0 / D, 1 - C, C).astype(np.uint8)  # bit-flip mutation
        cfit = np.array([f(g_of(m)) for m in C])
        P = np.vstack([P[e][None, :], C]); fit = np.concatenate([[fit[e]], cfit])
    e = int(np.argmin(fit))
    return g_of(P[e]), fit[e], g_of(P).sum(axis=1).mean()

def run_rs(f, rng):
    M = (rng.random((N * T, D)) < 0.5).astype(np.uint8)
    fit = np.array([f(m) for m in M]); e = int(np.argmin(fit))
    return M[e], fit[e], M.sum(axis=1).mean()

def configs():
    cfg = [("RandomSearch", "bits", lambda f, r: run_rs(f, r)),
           ("GA", "bits", lambda f, r: run_ga(f, r)),
           ("GA", "bits_flip", lambda f, r: run_ga(f, r, flip=True)),
           ("BPSO", "bits", lambda f, r: run_bpso(f, r)),
           ("BPSO", "bits_flip", lambda f, r: run_bpso(f, r, flip=True))]
    for algo in ("PSO", "GWO", "WOA", "SCA"):
        for enc in ("thr", "thr_flip", "S", "V"):
            cfg.append((algo, enc, (lambda a, e: (lambda f, r: run_cont(a, e, f, r)))(algo, enc)))
    return cfg

def main():
    t0 = time.time()
    p_lo = binom.cdf(D // 4, D, 0.5)
    print(f"D={D}, N={N}, T={T} (about {N*T} evaluations), R={R} runs per row")
    print(f"Reference (uniform random masks): mean |S| = {D/2:.1f}, sd = {np.sqrt(D)/2:.2f}, P(|S|<={D//4}) = {p_lo:.4f}")
    rows1, rows2 = [], []
    print("\nPILOT 1 - fitness-free landscape (fixed random value per mask)")
    print(f"{'algorithm':13s}{'encoding':10s}{'mean|S|':>9s}{'sd':>7s}{'min':>5s}{'max':>5s}{'P(<=10)':>9s}{'P(>=30)':>9s}{'final-pop mean|S|':>19s}")
    for ci, (algo, enc, fn) in enumerate(configs()):
        sizes, pops = [], []
        for r in range(R):
            rng = np.random.default_rng([20261208, 1, ci, r])
            m, _, pm = fn(f0_factory(100000 * (ci + 1) + r), rng)
            sizes.append(int(m.sum())); pops.append(pm)
        s = np.array(sizes)
        row = [algo, enc, s.mean(), s.std(ddof=1), s.min(), s.max(), (s <= D // 4).mean(), (s >= 3 * D // 4).mean(), np.mean(pops)]
        rows1.append(row)
        print(f"{algo:13s}{enc:10s}{row[2]:9.2f}{row[3]:7.2f}{row[4]:5d}{row[5]:5d}{row[6]:9.3f}{row[7]:9.3f}{row[8]:19.2f}")
    print("\nPILOT 2 - synthetic saturated objective: 5 relevant of 40, fitness = 0.99*error + 0.01*|S|/D (optimum |S| = 5)")
    print(f"{'algorithm':13s}{'encoding':10s}{'mean|S|':>9s}{'sd':>7s}{'all 5 found':>13s}{'exact optimum':>15s}{'mean fitness':>14s}")
    for ci, (algo, enc, fn) in enumerate(configs()):
        sizes, hits, exact, fits = [], [], [], []
        for r in range(R):
            rng = np.random.default_rng([20261208, 2, ci, r])
            f, rel = fs_factory(np.random.default_rng([20261208, 3, r]))   # same task for every row at run r
            m, bf, _ = fn(f, rng)
            h = int(m[rel].sum()) == len(rel)
            sizes.append(int(m.sum())); hits.append(h); exact.append(h and int(m.sum()) == len(rel)); fits.append(bf)
        s = np.array(sizes)
        row = [algo, enc, s.mean(), s.std(ddof=1), np.mean(hits), np.mean(exact), np.mean(fits)]
        rows2.append(row)
        print(f"{algo:13s}{enc:10s}{row[2]:9.2f}{row[3]:7.2f}{row[4]:13.3f}{row[5]:15.3f}{row[6]:14.5f}")
    with open("pilot1_fitness_free_landscape.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["algorithm", "encoding", "mean_size_best", "sd_size_best", "min", "max", "share_size_le_10", "share_size_ge_30", "final_population_mean_size"]); w.writerows(rows1)
    with open("pilot2_encoding_flip.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["algorithm", "encoding", "mean_size_best", "sd_size_best", "share_all_relevant_found", "share_exact_optimum", "mean_fitness"]); w.writerows(rows2)
    print(f"\nelapsed {time.time()-t0:.0f} s")

if __name__ == "__main__":
    main()
