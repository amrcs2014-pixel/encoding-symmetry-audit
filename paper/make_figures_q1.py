"""All figures of the manuscript (replaces old/make_figures.py and old/make_fig_uci.py), all drawn from the result files. Run from the project root.
Colour follows the direction of the fitness-free bias throughout: blue = pulled to few features,
orange = pulled to many, grey = no pull (palette checked for colour-vision deficiency)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                     "xtick.major.width": .6, "ytick.major.width": .6, "pdf.fonttype": 42})
FEW, MANY, NONE, INK = "#0072B2", "#D55E00", "#8a8a8a", "#222222"
NAME = {"GWO": "Grey wolf", "WOA": "Whale", "SCA": "Sine cosine", "HHO": "Harris hawks", "BPSO": "Binary PSO", "BAOA-S1LF": "BAOA-S1-LF"}
nm = lambda a: NAME.get(a, a)

# fitness-free size shift at D = 100 for the 15 optimisers of the real-data studies
a = pd.read_csv("results/stage1_atlas.csv"); a = a[(a.block == "main") & (a.D == 100) & a.enc.isin(["thr01", "bits"])].set_index("algo").shift_null_sd
v = pd.read_csv("results/stage5_f0.csv"); v = v[(v.D == 100) & (v.gmode == "std") & (v.N == 30) & v.named].set_index("algo")
ALG = ["GA", "BPSO", "PSO", "DE", "WOA", "HHO", "GWO", "AOA", "SCA", "bGWO1", "bGWO2", "BHHO-S1", "QBHHO-Q4", "BAOA-S1", "BAOA-S1LF"]
SH = pd.Series({x: (a[x] if x in a.index else v.shift_null_sd[x]) for x in ALG})
col = lambda x: FEW if SH[x] < -1 else MANY if SH[x] > 1 else NONE
DISP = "#444444"
col2 = lambda x: DISP if x == "WOA" else col(x)
save = lambda f, n: (f.savefig(f"paper/{n}.pdf", bbox_inches="tight"), f.savefig(f"paper/{n}.png", dpi=170, bbox_inches="tight"), plt.close(f))

# ---------------------------------------------------------------- overview schematic
fig, ax = plt.subplots(figsize=(7.2, 3.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 45); ax.axis("off")
def box(x, y, w, h, t, fc="white", ec=INK, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=.9))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else None)
def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=.9, color=INK, shrinkA=0, shrinkB=0))
box(0.5, 14, 18, 14, "Same task:\nsame data,\nseeds and budget", fc="#f2f2f2", fs=7.8)
for y, t, s in ((31, "Standard", "1 = keep"), (16.5, "Flipped", "1 = drop"), (2, "Randomised", "random order\nand meaning")):
    box(26, y, 19, 9, "", fc="white"); ax.text(35.5, y + 6.2, t, ha="center", va="center", fontweight="bold", fontsize=8.5)
    ax.text(35.5, y + 2.6, s, ha="center", va="center", fontsize=7.5, color="#444444")
    arrow((18.6, 21), (25.4, y + 4.5)); arrow((45.6, y + 4.5), (51.4, 21))
ax.text(35.5, 43.3, "Encoding of the mask", ha="center", va="center", fontsize=8, color="#444444")
box(52, 14, 15.5, 14, "Optimiser\n(unchanged)", fc="#f2f2f2", bold=True, fs=7.8)
arrow((67.6, 21), (71.9, 33)); arrow((67.6, 21), (71.9, 9))
box(72.5, 27, 27, 12, "", ec=NONE); ax.text(86, 35.6, "Same subset size", ha="center", fontweight="bold", fontsize=8.5)
ax.text(86, 30.2, "the result does not\ndepend on the labels", ha="center", va="center", fontsize=7.5, color="#444444")
box(72.5, 3, 27, 12, "", ec=MANY); ax.text(86, 11.6, "Different subset size", ha="center", fontweight="bold", fontsize=8.5)
ax.text(86, 6.2, "the encoding, not the\ndata, shaped the result", ha="center", va="center", fontsize=7.5, color="#444444")
save(fig, "fig_overview")

# ---------------------------------------------------------------- rank reversal (UCI)
K = pd.read_csv("results/stage6_uci_size_ranks.csv", index_col=0)
fig, ax = plt.subplots(figsize=(4.6, 4.9))
def spread(s, gap=.62):                                     # move labels apart, keep order
    y = s.sort_values().copy(); o = y.values.copy()
    for _ in range(200):
        for i in range(1, len(o)):
            if o[i] - o[i - 1] < gap:
                m = (gap - (o[i] - o[i - 1])) / 2; o[i - 1] -= m; o[i] += m
    return pd.Series(o, index=y.index)
L, R = spread(K["std"]), spread(K["flip"])
for x in K.index:
    c = col2(x); ax.plot([0, 1], [K.loc[x, "std"], K.loc[x, "flip"]], color=c, lw=1.6 if c != NONE else 1.1, marker="o", ms=4.5, alpha=.95 if c != NONE else .8, zorder=3 if c != NONE else 2)
    ax.text(-.05, L[x], nm(x), ha="right", va="center", fontsize=8, color=INK); ax.text(1.05, R[x], nm(x), ha="left", va="center", fontsize=8, color=INK)
ax.set_xlim(-.62, 1.62); ax.set_ylim(15.9, .4); ax.set_xticks([0, 1]); ax.set_xticklabels(["Standard encoding\n(1 = keep)", "Flipped encoding\n(1 = drop)"], fontsize=8.5)
ax.set_yticks([1, 5, 10, 15]); ax.set_ylabel("mean rank by subset size (1 = fewest features)")
ax.tick_params(axis="x", length=0); ax.spines["bottom"].set_visible(False)
h = [plt.Line2D([], [], color=c, lw=1.8, marker="o", ms=4.5) for c in (FEW, MANY, DISP, NONE)]
ax.legend(h, ["pulled to few features", "pulled to many features", "dispersion bias only", "no pull"], title="On the fitness-free landscape", title_fontsize=7.5, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2, columnspacing=1.2, handlelength=1.6)
save(fig, "fig_rank_reversal")

# ---------------------------------------------------------------- prediction against outcome
A = pd.read_csv("results/stage6_uci_across.csv"); F = A[A.versus == "flip"].set_index("algo").loc[ALG]
G5 = pd.read_csv("results/stage5_ids_gaps.csv"); G2 = pd.read_csv("results/stage2_gaps.csv")
Dn = {"unsw": 42, "ton": 40, "cic": 39}
ids = pd.concat([G2[G2.versus == "flip"], G5[G5.versus == "flip"]]); ids["g"] = 100 * ids.size_gap / ids.dataset.map(Dn); ids = ids.groupby("algo").g.mean().loc[ALG]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
OFF = {"BAOA-S1": (-6, 1), "BAOA-S1LF": (-6, -7), "GWO": (-6, 4), "bGWO2": (7, 0), "HHO": (-6, 0), "WOA": (-6, -8),
       "QBHHO-Q4": (7, 2), "AOA": (1, -10), "SCA": (7, 3), "bGWO1": (-7, 0), "BHHO-S1": (7, 3)}
CTRL = ("GA", "BPSO", "PSO", "DE")
RHO = {}
for ax, y, t in ((axs[0], 100 * F.frac_gap, "(a) 13 UCI datasets"), (axs[1], ids, "(b) 3 intrusion-detection datasets")):
    ax.axhline(0, color="k", lw=.5); ax.axvline(0, color="k", lw=.5); ax.axvspan(-1, 1, color="0.93", zorder=0)
    for x in ALG:
        ax.scatter(SH[x], y[x], s=34, color=col2(x), edgecolor="white", lw=.8, zorder=3)
        if x in CTRL: continue
        dx, dy = OFF[x]; ax.annotate(nm(x), (SH[x], y[x]), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, ha="left" if dx > 0 else "right", va="center", color=INK)
    ax.annotate("GA, binary PSO,\nPSO, DE", (0.02, y[list(CTRL)].mean()), xytext=(9, 30), textcoords="offset points", fontsize=6.8, ha="left", va="center", color=INK, arrowprops=dict(arrowstyle="-", lw=.5, color="#666666", shrinkB=3))
    r = stats.spearmanr(SH, y); RHO[t] = r
    ax.text(.97, .97, f"Spearman $\\rho$ = {r.statistic:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax.set_title(t, fontsize=9, loc="left"); ax.set_xlabel("size shift on the fitness-free landscape\n(null standard deviations, $D$ = 100)"); ax.set_xlim(-7.2, 5.2)
axs[0].set_ylabel("change in share of features on real data\nflipped minus standard (percentage points)")
fig.tight_layout(); save(fig, "fig_prediction")
print({k: (round(r.statistic, 3), r.pvalue) for k, r in RHO.items()})

# ---------------------------------------------------------------- atlas of the 26 published variants
fam = [("Binary grey wolf\n(Emary et al.)", [x for x in v.index if x.startswith("bGWO")]),
       ("Binary Harris hawks\n(Too et al.)", [x for x in v.index if "HHO" in x]),
       ("Binary arithmetic optimisation\n(Xu et al.)", [x for x in v.index if x.startswith("BAOA")])]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 5.3), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.06))
y, yt, yl, seps = 0, [], [], []
for f, xs in fam:
    for x in xs:
        s, d, m = v.shift_null_sd[x], v.var_ratio[x], bool(v.material[x]); c = (FEW if s < 0 else MANY) if abs(s) > 1 else NONE
        axs[0].hlines(y, 0, s, color=c, lw=2.2); axs[0].scatter(s, y, s=30, color=c if m else "white", edgecolor=c, lw=1.2, zorder=3)
        c2 = "#444444" if (d > 2 or d < .5) else NONE
        axs[1].hlines(y, 1, d, color=c2, lw=2.2); axs[1].scatter(d, y, s=30, color=c2 if (d > 2 or d < .5) else "white", edgecolor=c2, lw=1.2, zorder=3)
        yt.append(y); yl.append(x.replace("S1LF", "S1-LF").replace("S2LF", "S2-LF").replace("S3LF", "S3-LF").replace("V1LF", "V1-LF").replace("V2LF", "V2-LF").replace("V3LF", "V3-LF")); y += 1
    seps.append(y - .5); y += .6
axs[0].axvspan(-1, 1, color="0.93", zorder=0); axs[0].axvline(0, color="k", lw=.5); axs[1].axvspan(.5, 2, color="0.93", zorder=0); axs[1].axvline(1, color="k", lw=.5)
axs[0].set_yticks(yt); axs[0].set_yticklabels(yl, fontsize=7.5); axs[0].set_ylim(y - .2, -.8); axs[1].set_xscale("log"); axs[1].set_xticks([.5, 1, 2, 5, 10]); axs[1].set_xticklabels(["0.5", "1", "2", "5", "10"])
axs[0].set_xlabel("size shift (null standard deviations)\n$\\leftarrow$ too few features          too many $\\rightarrow$"); axs[1].set_xlabel("dispersion ratio (log scale)")
axs[0].set_title("(a) Mean subset size", fontsize=9, loc="left"); axs[1].set_title("(b) Spread of subset size", fontsize=9, loc="left")

axs[0].set_xlim(-6.6, 4.4); axs[1].tick_params(axis="y", length=0)
save(fig, "fig_variants")
print("material", int(v.material.sum()), "of", len(v))

# ---------------------------------------------------------------- heatmap optimiser x dataset (UCI)
U = pd.read_csv("results/stage6_uci_gaps.csv"); U = U[U.versus == "flip"]
I = pd.read_csv("data/uci/info.csv").sort_values("D"); DS = list(I.dataset)
DL = {"wdbc": "WDBC", "wpbc": "WPBC", "dermatology": "Dermatology", "ionosphere": "Ionosphere", "soybean": "Soybean", "landsat": "Landsat", "sonar": "Sonar", "libras": "Libras",
      "hillvalley": "Hill-Valley", "musk1": "Musk 1", "splice": "Splice", "semeion": "Semeion", "arrhythmia": "Arrhythmia"}
order = list(F.frac_gap.sort_values(ascending=False).index)
Z = U.pivot(index="algo", columns="dataset", values="frac_gap").loc[order, DS] * 100
S = U.pivot(index="algo", columns="dataset", values="p_macro_f1_holm").loc[order, DS] < .05
E = U.pivot(index="algo", columns="dataset", values="macro_f1_gap").loc[order, DS]
cm = LinearSegmentedColormap.from_list("d", [MANY, "#f0b48c", "#eeeeee", "#9cc4e0", FEW])
fig, ax = plt.subplots(figsize=(7.2, 4.3))
im = ax.imshow(Z.values, cmap=cm, vmin=-70, vmax=70, aspect="auto")
ax.set_xticks(np.arange(-.5, len(DS)), minor=True); ax.set_yticks(np.arange(-.5, len(order)), minor=True); ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(which="both", length=0)
for i in range(len(order)):
    for j in range(len(DS)):
        z = Z.values[i, j]; ax.text(j, i, f"{z:+.0f}" if abs(z) >= .5 else "0", ha="center", va="center", fontsize=6.6, color="white" if abs(z) > 42 else INK)
        if S.values[i, j]:
            ax.text(j + .38, i - .3, "▲" if E.values[i, j] > 0 else "▼", ha="center", va="center", fontsize=5.5, color="white" if abs(z) > 42 else INK)
ax.set_xticks(range(len(DS))); ax.set_xticklabels([f"{DL[d]} ({int(I.set_index('dataset').D[d])})" for d in DS], fontsize=7, rotation=45, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(order))); ax.set_yticklabels([nm(x) for x in order], fontsize=7.5)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=.03, pad=.02); cb.set_label("change in share of features returned,\nflipped minus standard (percentage points)", fontsize=7.5); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, length=0)
ax.set_xlabel("dataset (number of features)", fontsize=8)
save(fig, "fig_heatmap")
print("significant F1 cells", int(S.values.sum()))

# ---------------------------------------------------------------- intrusion-detection figure, redrawn
s2 = pd.read_csv("results/stage2_summary.csv"); s2 = s2[(s2.w == .01) & (s2["T"] == 100)]; g2 = G2[G2.versus == "flip"]
O = ["GA", "BPSO", "PSO", "DE", "WOA", "HHO", "GWO", "AOA", "SCA"]
TT = {"unsw": "UNSW-NB15 ($D$ = 42)", "ton": "TON_IoT ($D$ = 40)", "cic": "CICIoT2023 ($D$ = 39)"}
MK = {"shuf": ("s", "shuffled"), "rand": ("|", "randomised"), "std": ("o", "standard"), "flip": ("D", "flipped")}
def mark(ax, x, y, g, c, horiz=False):
    if g == "std": ax.scatter(x, y, marker="o", s=24, color=c, edgecolor="white", lw=.6, zorder=4)
    elif g == "flip": ax.scatter(x, y, marker="D", s=20, color="white", edgecolor=c, lw=1.2, zorder=4)
    elif g == "rand": ax.scatter(x, y, marker="_" if not horiz else "|", s=70, color=c, lw=1.4, zorder=3)
    else: ax.scatter(x, y, marker="s", s=9, color="#b0b0b0", zorder=2)
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey="row", gridspec_kw=dict(height_ratios=[1.5, 1], hspace=.12, wspace=.08))
for k, d in enumerate(("unsw", "ton", "cic")):
    ax = axs[0, k]; x = s2[s2.dataset == d].set_index(["algo", "gmode"])
    for i, al in enumerate(O):
        c = col2(al); ax.vlines(i, x.loc[(al, "std"), "size"], x.loc[(al, "flip"), "size"], color=c, lw=1.6, alpha=.45, zorder=1)
        for g in MK: mark(ax, i + (-.28 if g == "shuf" else 0), x.loc[(al, g), "size"], g, c)
    ax.set_title(TT[d], fontsize=9); ax.set_ylim(0, 33)
    ax = axs[1, k]; y = g2[g2.dataset == d].set_index("algo").loc[O]; sg = y.p_macro_f1_holm < .05
    ax.axhspan(-y.macro_f1_noise_sd.mean(), y.macro_f1_noise_sd.mean(), color="0.93", zorder=0); ax.axhline(0, color="k", lw=.5)
    ax.bar(range(len(O)), y.macro_f1_gap, width=.6, color=[INK if q else "#c4c4c4" for q in sg])
    ax.set_xticks(range(len(O))); ax.set_xticklabels([nm(q) for q in O], rotation=45, ha="right", rotation_mode="anchor", fontsize=7.5); ax.set_ylim(-.043, .043)
axs[0, 0].set_ylabel("features returned\n(mean of 30 seeds)"); axs[1, 0].set_ylabel("change in test macro-F1\nflipped minus standard")
def enc_handles(horiz=False):
    return [plt.Line2D([], [], color=INK, marker="o", ls="", ms=5, mec="white"), plt.Line2D([], [], color=INK, marker="D", ls="", ms=4.5, mfc="white", mew=1.2),
            plt.Line2D([], [], color=INK, marker="|" if horiz else "_", ls="", ms=8, mew=1.4), plt.Line2D([], [], color="#b0b0b0", marker="s", ls="", ms=3.5)]
axs[0, 0].legend(enc_handles(), ["standard", "flipped", "randomised", "shuffled"], frameon=False, fontsize=7.5, loc="upper left", ncol=2, columnspacing=.8, handletextpad=.2, borderaxespad=.1)
hc = [plt.Line2D([], [], color=c, lw=2) for c in (FEW, DISP, NONE)]
axs[0, 2].legend(hc, ["pulled to few", "dispersion bias", "no pull"], frameon=False, fontsize=7.5, loc="lower right", borderaxespad=.1, handlelength=1.4, labelspacing=.25)
h = [plt.Rectangle((0, 0), 1, 1, color=INK), plt.Rectangle((0, 0), 1, 1, color="#c4c4c4")]
axs[1, 1].legend(h, ["adjusted $p$ < 0.05", "not significant"], frameon=False, fontsize=7.5, loc="upper left", ncol=1, labelspacing=.25, borderaxespad=.1)
save(fig, "fig3_ids")


# ---------------------------------------------------------------- size shift by box (Figure 2)
at = pd.read_csv("results/stage1_atlas.csv"); at = at[at.block == "main"]; Ds = [20, 50, 100, 300]
C7 = ["PSO", "DE", "WOA", "GWO", "HHO", "SCA", "AOA"]; MS = {"PSO": "o", "DE": "s", "WOA": "X", "GWO": "o", "HHO": "s", "SCA": "^", "AOA": "D"}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True, gridspec_kw=dict(wspace=.07))
for k, (enc, ttl) in enumerate((("thr01", "(a) Box [0, 1]"), ("thr_neg", "(b) Box [$-$1, 0]"), ("thr_sym", "(c) Box [$-$1, 1]"))):
    ax = axs[k]; ax.axhspan(-1, 1, xmax=.66, color="0.93", zorder=0); ax.plot([-.2, 3.05], [0, 0], color="k", lw=.5); ends = {}
    for al in C7:
        d = at[(at.algo == al) & (at.enc == enc)].set_index("D").loc[Ds].shift_null_sd; c = col2(al)
        ax.plot(range(4), d, color=c, marker=MS[al], ms=4.5, lw=1.5 if c != NONE else 1.1, mec="white", mew=.5, zorder=3 if c != NONE else 2); ends[al] = d.iloc[-1]
    if k < 2:
        lab = {"GWO": "Grey wolf", "HHO": "Harris hawks", "SCA": "Sine cosine", "AOA": "AOA", "WOA": "Whale"}; yy = pd.Series({a_: ends[a_] for a_ in lab}); yy["PSO, DE"] = 0.0
        o = yy.sort_values(); pos = o.values.copy()
        for _ in range(200):
            for i in range(1, len(pos)):
                if pos[i] - pos[i - 1] < 1.9: m = (1.9 - (pos[i] - pos[i - 1])) / 2; pos[i - 1] -= m; pos[i] += m
        for a_, yv in zip(o.index, pos): ax.text(3.12, yv, lab.get(a_, a_), fontsize=7, va="center", color=INK)
    else:
        ax.text(3.12, 0, "all seven", fontsize=7, va="center", color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(Ds); ax.set_xlim(-.2, 4.75); ax.set_ylim(-17, 17); ax.set_title(ttl, fontsize=8.5, loc="left"); ax.set_xlabel("number of features $D$")
axs[0].set_ylabel("size shift (null standard deviations)")
save(fig, "fig1_size_shift")

# ---------------------------------------------------------------- dispersion ratio (Figure 3)
E4 = [("thr01", "o", "threshold on [0, 1]"), ("thr_sym", "s", "threshold on [$-$1, 1]"), ("S", "^", "S transfer"), ("V", "D", "V transfer")]
fig, ax = plt.subplots(figsize=(4.6, 3.0)); ax.axvspan(.5, 2, color="0.93", zorder=0); ax.axvline(1, color="k", lw=.5)
for i, al in enumerate(C7):
    vals = [at[(at.algo == al) & (at.enc == e) & (at.D == 100)].var_ratio.iloc[0] for e, *_ in E4]
    ax.hlines(i, min(vals), max(vals), color="0.8", lw=1.2, zorder=1)
    for (e, m, _), q in zip(E4, vals):
        out = q > 2 or q < .5; ax.scatter(q, i, marker=m, s=30, color=DISP if out else "white", edgecolor=DISP if out else NONE, lw=1.1, zorder=3)
ax.set_xscale("log"); ax.set_xticks([.5, 1, 2, 5, 10, 20, 40]); ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "40"]); ax.set_yticks(range(len(C7))); ax.set_yticklabels([nm(q) for q in C7]); ax.invert_yaxis()
ax.set_xlabel("dispersion ratio at $D$ = 100 (log scale; 1 is the null)")
ax.legend([plt.Line2D([], [], color=DISP, marker=m, ls="", ms=5, mfc="white", mew=1.1) for _, m, _ in E4], [l for *_, l in E4], frameon=False, fontsize=7.5, loc="lower right", labelspacing=.3, handletextpad=.2)
save(fig, "fig2_dispersion")

# ---------------------------------------------------------------- UCI summary (Figure 6)
R_ = A[A.versus == "rand"].set_index("algo"); Fo = F.sort_values("frac_gap")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=.32))
ax = axs[0]
for i, al in enumerate(Fo.index):
    c = col2(al); ax.hlines(i, Fo.frac_std[al] * 100, Fo.frac_other[al] * 100, color=c, lw=1.6, alpha=.45, zorder=1)
    mark(ax, R_.frac_other[al] * 100, i, "rand", c, horiz=True); mark(ax, Fo.frac_std[al] * 100, i, "std", c); mark(ax, Fo.frac_other[al] * 100, i, "flip", c)
ax.set_yticks(range(len(Fo))); ax.set_yticklabels([nm(q) + ("*" if p_ < .05 else "") for q, p_ in zip(Fo.index, Fo.p_frac_holm)], fontsize=7.5); ax.set_xlim(0, 75); ax.set_ylim(-.7, len(Fo) + 1.4)
ax.set_xlabel("share of features returned (%), mean of 13 datasets"); ax.set_title("(a) Subset size follows the encoding", fontsize=8.5, loc="left")
ax.legend(enc_handles(True)[:3], ["standard", "flipped", "randomised"], frameon=False, fontsize=7.5, loc="upper center", ncol=3, columnspacing=1, handletextpad=.2, borderaxespad=0)
ax = axs[1]; x = U.copy(); x["c"] = x.algo.map(col2); sg = x.p_macro_f1_holm < .05
ax.axhline(0, color="k", lw=.5); ax.axvline(0, color="k", lw=.5)
ax.scatter(100 * x.frac_gap[~sg], x.macro_f1_gap[~sg], s=9, color="#cfcfcf", zorder=1)
ax.scatter(100 * x.frac_gap[sg], x.macro_f1_gap[sg], s=24, color=x.c[sg], edgecolor="white", lw=.5, zorder=3)
sx = x[sg].assign(q=lambda t: list(zip(np.sign(t.frac_gap).astype(int), np.sign(t.macro_f1_gap).astype(int))))
for (qx, qy), t in sx.groupby("q"):
    ds = [DL[d_] for d_ in DS if d_ in set(t.dataset)]; txt = ",\n".join(", ".join(ds[k:k + 2]) for k in range(0, len(ds), 2))
    ax.text(94 if qx > 0 else -69, .083 if qy > 0 else -.136, txt, fontsize=6.6, ha="right" if qx > 0 else "left", va="top" if qy > 0 else "bottom", color=INK, linespacing=1.15)
    print("quadrant", qx, qy, ds)
ax.set_xlim(-72, 98); ax.set_ylim(-.14, .087); ax.set_xlabel("change in share of features (points),\nflipped minus standard"); ax.set_ylabel("change in test macro-F1"); ax.set_title("(b) The effect on accuracy depends on the dataset", fontsize=8.5, loc="left")
fig.legend([plt.Line2D([], [], color=c, lw=2) for c in (FEW, MANY, DISP, NONE)], ["pulled to few features", "pulled to many", "dispersion bias", "no pull"], frameon=False, fontsize=7.5, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.17))
save(fig, "fig4_uci")
