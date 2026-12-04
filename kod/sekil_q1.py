"""Q1 sekilleri: figures/q1_*.pdf. Palet: dataviz ilk uc yuva (#2a78d6 mavi, #eb6834 turuncu, #1baf7a aqua) + gri."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = B + "figures/"; BL, OR, AQ, GR, LG, TX = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#c9c8c3", "#0b0b0b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GR, "axes.labelcolor": TX, "xtick.color": GR, "ytick.color": GR, "text.color": TX, "axes.titlesize": 9, "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42, "lines.linewidth": 2})
MN = {"RandomForest": "Random forest", "ExtraTrees": "Extra trees", "Ridge": "Ridge"}
rd = lambda f: pd.read_csv(R + f)
def sv(f, n): f.savefig(O + n + ".pdf"); f.savefig(O + n + ".png", dpi=180); plt.close(f)

# 1 yayilim + Lorenz
G = rd("e14_gruplar.csv"); cum = np.load(R + "e14_lorenz.npz")["cum"]
f, ax = plt.subplots(1, 2, figsize=(7.1, 3), constrained_layout=True)
for k, c in (("other", GR), ("cuprate", BL), ("iron-based", OR)):
    z = G[G.family == k]; ax[0].scatter(z.tc, np.maximum(z.sd, .02), s=6, alpha=.35, color=c, lw=0, label=k.capitalize())
ax[0].set_yscale("log"); ax[0].set_xlabel("Mean $T_c$ of composition (K)"); ax[0].set_ylabel("Within-composition s.d. (K)"); ax[0].set_title("(a) Spread of replicated compositions"); ax[0].set_xlim(-3, 155)
h, l = ax[0].get_legend_handles_labels(); ax[0].legend([h[i] for i in (1, 2, 0)], [l[i] for i in (1, 2, 0)], markerscale=2.5, handletextpad=.2, loc="lower right")
x = np.arange(1, len(cum) + 1) / len(cum) * 100; ax[1].plot(x, 100 * cum, color=BL); ax[1].set_xscale("log")
for q in (1, 10): v = 100 * cum[int(q / 100 * len(cum)) - 1]; ax[1].plot([q], [v], "o", color=OR, ms=7); ax[1].annotate("top %d%% carry %.0f%%" % (q, v), (q, v), textcoords="offset points", xytext=(8, -12), fontsize=8)
ax[1].set_xlabel("Compositions, ranked by contribution (%)"); ax[1].set_ylabel("Cumulative share of $F$ (%)"); ax[1].set_title("(b) Concentration of the floor"); ax[1].set_ylim(0, 103); sv(f, "q1_spread")

# 2 ayristirma
a = rd("e8_ayristirma.csv"); a = a[a.model != "Ridge"].sort_values("mse_rep", ascending=False); yy = np.arange(len(a)); f, ax = plt.subplots(figsize=(7.1, 2.9), constrained_layout=True)
ax.barh(yy, a.D, color=BL, height=.62, edgecolor="white", lw=1.5); ax.barh(yy, a.F - a.D, left=a.D, color="#8ab8ea", height=.62, edgecolor="white", lw=1.5); ax.barh(yy, a.excess_over_F, left=a.F, color=LG, height=.62, edgecolor="white", lw=1.5)
for i, r in enumerate(a.itertuples()): ax.text(r.mse_rep + .8, i, "%.1f" % r.mse_rep, va="center", fontsize=8)
ax.set_yticks(yy, [MN.get(m, m) for m in a.model]); ax.set_xlabel("Squared error on replicated rows (K$^2$)"); ax.set_xlim(0, 112)
for x0, t in ((D / 2, "within-group bound $D$"), (F - (F - D) / 2, "$F-D$"), (F + 18, "beyond $F$")): ax.text(x0, len(a) - .35, t, ha="center", va="bottom", fontsize=8)
ax.set_ylim(-.6, len(a) + .05); sv(f, "q1_decomp")

# 3 iki rejim
e = rd("e8_siralama.csv"); p = e.pivot(index="model", columns="subset", values="rmse").drop(index="Ridge"); p = p.sort_values("all rows"); f, ax = plt.subplots(figsize=(5.4, 3.2), constrained_layout=True); xx = [0, 1, 2]
COL = {"ExtraTrees": OR, "CatBoost": BL}
for m in p.index:
    c = COL.get(m, LG if m != "MLP" else LG); v = [p.loc[m, s] for s in ("replicated", "all rows", "single")]; ax.plot(xx, v, "-o", color=c, ms=6, zorder=3 if m in COL else 2, lw=2 if m in COL else 1.5)
yl = p["single"].sort_values(); pos = []; last = -9
for m, v in yl.items(): q = max(v, last + .075); pos.append((m, v, q)); last = q
for m, v, q in pos: ax.annotate(MN.get(m, m), (2, v), (2.07, q), va="center", fontsize=8, color=TX)
ax.set_xticks(xx, ["Replicated rows\n(n = 8521)", "All rows\n(n = 21263)", "Single rows\n(n = 12742)"]); ax.set_ylabel("Grouped RMSE (K)"); ax.set_xlim(-.15, 2.75); sv(f, "q1_rank")

# 4 kurasyon
c = rd("e5_ayristirma.csv"); RN = {"sd5": "s.d. ≤ 5 K", "sd5/2": "s.d. ≤ 5 or 2 K", "rsd20": "rel. s.d. ≤ 20%"}; f, ax = plt.subplots(1, 3, figsize=(7.1, 2.8), constrained_layout=True, sharey=True, sharex=True)
for a_, m in zip(ax, ("LightGBM", "XGBoost", "ExtraTrees")):
    z = c[c.model == m].set_index("rule").loc[list(RN)]; yy = np.arange(3)
    for j, (col, cl, lb) in enumerate((("easing", BL, "Test easing"), ("gain_unfiltered", OR, "Change on all groups"))): a_.barh(yy + (.19 if j == 0 else -.19), z[col], height=.34, color=cl, label=lb)
    a_.axvline(0, color=GR, lw=.8); a_.set_yticks(yy, list(RN.values())); a_.set_title(MN.get(m, m)); a_.set_xlabel("RMSE gain (K)")
f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=2); sv(f, "q1_curation")

# 5 ogrenme egrisi + yarivariogram
z = rd("e7_ozet.csv"); v = rd("e13_variogram.csv"); f, ax = plt.subplots(1, 2, figsize=(7.1, 3), constrained_layout=True)
for m, cl, mk in (("LightGBM", BL, "o"), ("ExtraTrees", OR, "s"), ("MLP", AQ, "^")):
    q = z[z.model == m]; ax[0].plot(q.ntrain, q.excess, "-", marker=mk, color=cl, ms=6, label=MN.get(m, m))
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Training rows"); ax[0].set_ylabel("Error beyond $F$ (K$^2$)"); ax[0].legend(); ax[0].set_title("(a) Learning curve, replicated rows"); ax[0].set_xticks([2000, 5000, 10000, 17000], ["2k", "5k", "10k", "17k"]); ax[0].set_yticks([30, 50, 100], ["30", "50", "100"]); ax[0].minorticks_off()
for nm, cl, mk, lb in ((False, BL, "o", "All pairs"), (True, OR, "s", "Pairs of single compositions")):
    q = v[(v.subset == "all") & (v.singles_only == nm)]; ax[1].plot(q.d_mean, q.semivar, "-", marker=mk, color=cl, ms=6, label=lb)
ax[1].axhline(F, color=GR, lw=1.2, ls="--"); ax[1].text(.4, F - 4, "replicate floor $F$", ha="right", va="top", fontsize=8); ax[1].set_xscale("log"); ax[1].set_xlabel("L1 distance between compositions"); ax[1].set_ylabel("Semivariance of $T_c$ (K$^2$)"); ax[1].legend(loc="lower right", bbox_to_anchor=(1, .1)); ax[1].set_ylim(0, 190); ax[1].set_title("(b) Near-replicate spread"); sv(f, "q1_curve")

# 6 gurultu rejimi
g6 = rd("e6_fark.csv"); f, ax = plt.subplots(figsize=(4.6, 3), constrained_layout=True); xx = [0, .5, 1, 2]
for m, cl, mk, lb in (("RCN estimated", BL, "o", "Replicate weights"), ("Huber5", OR, "s", "Huber, 5 K"), ("MAE", AQ, "^", "Absolute error")):
    q = g6.groupby("kappa")[m].agg(["mean", "min", "max"]); ax.errorbar(xx, q["mean"], yerr=[q["mean"] - q["min"], q["max"] - q["mean"]], color=cl, marker=mk, ms=6, capsize=3, lw=2, label=lb)
ax.axhline(0, color=GR, lw=1); ax.set_xlabel(r"Added label noise $\kappa$"); ax.set_ylabel("RMSE minus squared error\non group means (K)"); ax.set_xticks(xx); ax.legend(); sv(f, "q1_noise")

# 7 aralik
i = rd("e10_ozet.csv"); f, ax = plt.subplots(1, 2, figsize=(7.1, 3), constrained_layout=True); ML = [("constant", "Constant", LG, "D"), ("replicate", "Replicate scaled", BL, "o"), ("residual", "Residual scaled", OR, "s"), ("CQR", "CQR", AQ, "^")]
for k, lb, cl, mk in ML: q = i[i.method == k].sort_values("alpha"); ax[0].plot(100 * (1 - q.alpha), q.iscore, "-", marker=mk, color=cl, ms=6, label=lb)
ax[0].set_xlabel("Nominal coverage (%)"); ax[0].set_ylabel("Interval score (K)"); ax[0].legend(); ax[0].set_title("(a) Interval score"); ax[0].set_xticks([80, 90, 95])
q = i[i.alpha == .1].set_index("method"); fm = ["c_cuprate", "c_iron-based", "c_other"]; w = .19
for j, (k, lb, cl, mk) in enumerate(ML): ax[1].plot(np.arange(3) + (j - 1.5) * .13, 100 * q.loc[k, fm].to_numpy(float), mk, color=cl, ms=7, label=lb)
ax[1].axhline(90, color=GR, lw=1, ls="--"); ax[1].set_xticks(range(3), ["Cuprate", "Iron-based", "Other"]); ax[1].set_ylabel("Coverage at nominal 90% (%)"); ax[1].set_title("(b) Coverage by family"); ax[1].set_xlim(-.5, 2.5); sv(f, "q1_interval")
