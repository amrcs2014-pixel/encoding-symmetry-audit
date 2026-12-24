"""Stage 5d (post hoc): does the fitness-free landscape predict the ranking of variants by subset size
that the papers themselves report?  Too et al. 2019, Table 8 (12 variants, 22 datasets) and
Xu et al. 2023, Tables 6 and 12 (6 + 6 variants, 20 datasets). Reads results/published_sizes_*.csv
(numbers transcribed from the papers) and results/stage5_f0.csv. p: 100000 random relabellings."""
import numpy as np, pandas as pd
from scipy import stats
f0 = pd.read_csv("results/stage5_f0.csv")
f0 = f0[(f0.D == 100) & (f0.gmode == "std") & (f0.N == 30)].set_index("algo").mean_size
rng = np.random.default_rng(20261212)
out = []
for name, sign in (("too2019", 1), ("xu2023_table6", 1), ("xu2023_table12", 1)):
    P = pd.read_csv(f"results/published_sizes_{name}.csv")
    cols = [c for c in P.columns if c != "dataset"]
    R = P[cols].rank(axis=1).mean()
    x = f0[cols]
    rho = stats.spearmanr(x, R)[0]
    null = np.array([stats.spearmanr(x, rng.permutation(R.values))[0] for _ in range(20000)])
    per = np.array([stats.spearmanr(x, r)[0] for r in P[cols].values if np.ptp(r) > 0])
    out.append(dict(source=name, variants=len(cols), datasets=len(P), spearman=rho, p_two_sided=((np.abs(null) >= abs(rho) - 1e-12).sum() + 1) / 20001,
                    datasets_positive=int((per > 0).sum()), datasets_used=len(per)))
    print(name); print(pd.DataFrame(dict(f0_D100=x, published_mean_rank=R)).round(2).T.to_string())
o = pd.DataFrame(out); o.to_csv("results/stage5_published_vs_f0.csv", index=False); print(o.round(4).to_string(index=False))
