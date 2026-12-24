"""Tests of the returned masks against the uniform-mask null (sizes iid Binomial(D, 1/2))."""
import numpy as np
from scipy import stats

_null_cache = {}


def _null_var_ratio(D, R, B=20000):
    key = (D, R)
    if key not in _null_cache:
        rng = np.random.default_rng([424242, D, R])
        out = np.empty(B)
        for s in range(0, B, 2000):
            out[s:s + 2000] = rng.binomial(D, 0.5, (2000, R)).var(axis=1, ddof=1) / (D / 4)
        _null_cache[key] = np.sort(out)
    return _null_cache[key]


def f0_metrics(sizes, freq, D):
    R = len(sizes)
    null_sd = np.sqrt(D) / 2
    shift = sizes.mean() - D / 2
    # exact: the total number of selected bits over R runs is Binomial(R*D, 1/2) under the null
    p_mean = stats.binomtest(int(sizes.sum()), R * D, 0.5).pvalue
    vr = sizes.var(ddof=1) / (D / 4)
    nv = _null_var_ratio(D, R)
    lo = (np.searchsorted(nv, vr, side="right") + 1) / (len(nv) + 1)
    hi = (len(nv) - np.searchsorted(nv, vr, side="left") + 1) / (len(nv) + 1)
    p_disp = min(1.0, 2 * min(lo, hi))
    # tails: runs outside the central 99% interval of Binomial(D, 1/2)
    q_lo, q_hi = stats.binom.ppf(0.005, D, 0.5), stats.binom.ppf(0.995, D, 0.5)
    tail_lo, tail_hi = (sizes < q_lo).mean(), (sizes > q_hi).mean()
    # per-feature selection frequency: heterogeneity around the pooled rate, and trend with position
    ph = freq.sum() / (R * D)
    if 0 < ph < 1:
        chi = ((freq - R * ph) ** 2).sum() / (R * ph * (1 - ph))
        p_pos = stats.chi2.sf(chi, D - 1)
    else:
        p_pos = 1.0
    if np.ptp(freq) > 0:
        rho, p_trend = stats.spearmanr(np.arange(D), freq)
    else:
        rho, p_trend = 0.0, 1.0
    return dict(mean_size=sizes.mean(), shift=shift, shift_null_sd=shift / null_sd, p_mean=p_mean,
                var_ratio=vr, p_disp=p_disp, tail_lo=tail_lo, tail_hi=tail_hi,
                share_empty=(sizes == 0).mean(), share_full=(sizes == D).mean(),
                freq_min=freq.min() / R, freq_max=freq.max() / R, p_position=p_pos,
                trend_rho=rho, p_trend=p_trend)


def holm(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    adj = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[o] = np.minimum(adj, 1.0)
    return out
