"""Q1 surumu: results/*.csv -> tex/tq_*.tex. Tablolara elle sayi yazilmaz. E1 dosyasi yoksa tq_tuned yazilmaz."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
T = B + "tex/"
rd = lambda f: pd.read_csv(R + f)
MN = {"RandomForest": "Random forest", "ExtraTrees": "Extra trees", "Ridge": "Ridge regression", "kNN": "Nearest neighbours", "mean": "Training mean"}
mn = lambda k: MN.get(k, k)


def table(name, caption, label, cols, head, body, star=False, size="\\small"):
    e = "table*" if star else "table"
    rows = "\n".join(r if r.startswith("\\midrule") else r + " \\\\" for r in body)
    open(T + name, "w", encoding="utf8", newline="\n").write(
        "\\begin{%s}[t]\n\\centering\n\\caption{%s}\\label{%s}\n%s\n\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\end{%s}\n" % (e, caption, label, size, cols, head, rows, e))


def bf(v, col, f="%.2f", low=True):
    b = np.nanmin(col) if low else np.nanmax(col)
    return ("\\textbf{%s}" if v == b else "%s") % (f % v)


# 1 taban + duyarlilik
t, e4 = rd("tab_taban.csv"), rd("e4_duyarlilik.csv").set_index("kind")
body = []
for r in t.itertuples():
    nm = r.variant.replace("81-feature, ", "").replace("sd>30 K", "s.d. $>30$ K").replace("grouping: 81-feature", "81 descriptors (reference)").replace("grouping: formula string", "Formula string").replace("grouping: normalised composition", "Normalised composition").replace("family: cuprate", "Cuprates").replace("family: iron-based", "Iron-based").replace("family: other", "Other materials")
    nm = nm[0].upper() + nm[1:] if not nm.startswith("81") else nm
    body.append("%s & %d & %d & %.2f & %.2f & %.2f" % (nm, r.satir, r.grup, r.F, r.sd, r.medyan_sd))
for k, nm in (("groups of two only", "Groups of two rows"), ("groups of three or more only", "Groups of three or more rows"), ("most extreme row dropped in groups of three or more", "Most extreme row dropped")):
    r = e4.loc[k]; body.append("%s & %d & %d & %.2f & %.2f & %.2f" % (nm, r.rows, r.groups, r.F, np.sqrt(r.F), r.med_sd))
table("tq_floor.tex", "Replicate floor under alternative definitions and subsets.", "tab:floor", "lrrrrr", "Variant & Rows & Groups & $F$ (K$^2$) & $\\sqrt{F}$ (K) & Median s.d. (K)", body)

# 2 simulasyon
s = rd("e3_simulasyon.csv")
table("tq_sim.tex", "Relative bias of four floor estimators in simulation.", "tab:sim", "lrrrrr",
      "Scenario & $F$ & Pooled variance & Squared median s.d. & $D$ & Coverage",
      ["%s & %+.1f\\%% & %+.1f\\%% & %+.1f\\%% & %+.1f\\%% & %.3f" % (r.scenario.capitalize().replace("Heavy-tailed", "Heavy tailed").replace("Size-correlated", "Size correlated"), 100 * r.bias_F, 100 * r.bias_pooled, 100 * r.bias_median2, 100 * r.bias_D, r.boot_cover) for r in s.itertuples()])

# 3 en buyuk katkilar
import re
q = rd("e14_top10.csv")


def chem(f):
    return "".join("%s$_{%s}$" % (a, b) if b and b != "1" else a for a, b in re.findall(r"([A-Z][a-z]?)([0-9.]*)", f))


def rng_(v): z = np.array([float(x) for x in v.split(";")]); return "%g--%g" % (z.min(), z.max())


table("tq_top.tex", "Ten compositions with the largest contribution to the floor.", "tab:top", "lrrrrl", "Formula & Rows & Mean $T_c$ (K) & s.d. (K) & Share of $F$ (\\%) & Range (K)",
      ["%s & %d & %.1f & %.1f & %.1f & %s" % (chem(r.formula), r.n, r.tc, r.sd, 100 * r.share_F, rng_(r.vals)) for r in q.itertuples()])

# 4 ogreniciler: rastgele ve grup
E = {}
rows = []
for m in ("XGBoost", "LightGBM", "ExtraTrees", "CatBoost", "RandomForest", "MLP", "Ridge"):
    r_ = {}
    for sp in ("random", "group"):
        a = [np.load(R + "final05_oof/%s_%s_%d.npz" % (m, sp, k))["p"] for k in range(5)]
        z = [np.sqrt(((p - y) ** 2).mean()) for p in a]; r_[sp] = (np.mean(z), np.std(z, ddof=1)); r_[sp + "_mae"] = np.mean([np.abs(p - y).mean() for p in a])
        r_[sp + "_r2"] = np.mean([1 - ((p - y) ** 2).mean() / y.var() for p in a]); r_[sp + "_rep"] = np.sqrt(np.mean([((p - y) ** 2)[rep].mean() for p in a]))
    rows.append(dict(model=m, r=r_["random"][0], gr=r_["group"][0], sd=r_["group"][1], mae=r_["group_mae"], r2=r_["group_r2"], rep=r_["group_rep"], opt=100 * (1 - r_["random"][0] / r_["group"][0])))
M = pd.DataFrame(rows).sort_values("gr"); save(M, "q1_ogrenici.csv"); print(M.round(3).to_string())
table("tq_models.tex", "Learners at fixed settings under random and grouped folds.", "tab:models", "lrrrrrr",
      "Learner & RMSE$\\downarrow$, random & RMSE$\\downarrow$, grouped & s.d. & MAE$\\downarrow$ & $R^2\\uparrow$ & Optimism (\\%)",
      ["%s & %s & %s & %.2f & %s & %s & %.1f" % (mn(r.model), bf(r.r, M.r), bf(r.gr, M.gr), r.sd, bf(r.mae, M.mae), bf(r.r2, M.r2, "%.3f", False), r.opt) for r in M.itertuples()], size="\\footnotesize")

# 5 ayristirma
a = rd("e8_ayristirma.csv").sort_values("mse_rep")
table("tq_decomp.tex", "Decomposition of squared error on replicated rows.", "tab:decomp", "lrrrrr",
      "Learner & MSE & $D$ share & $F$ share & Beyond $F$ & Group-mean error",
      ["%s & %.1f & %.2f [%.2f, %.2f] & %.2f [%.2f, %.2f] & %.1f [%.1f, %.1f] & %.1f" % (mn(r.model), r.mse_rep, r.share_D, r.share_D_lo, r.share_D_hi, r.share_F, r.share_F_lo, r.share_F_hi, r.excess_over_F, r.exc_lo, r.exc_hi, r.between) for r in a.itertuples()])

# 6 alt kume siralamasi
e = rd("e8_siralama.csv"); pv, pk = e.pivot(index="model", columns="subset", values="rmse"), e.pivot(index="model", columns="subset", values="rank")
pv = pv.sort_values("all rows")
table("tq_rank.tex", "Error and rank of each learner by row type.", "tab:rank", "lrrr", "Learner & RMSE$\\downarrow$, all rows & RMSE$\\downarrow$, replicated & RMSE$\\downarrow$, single",
      ["%s & %s" % (mn(k), " & ".join("%s (%d)" % (bf(pv[c][k], pv[c]), pk[c][k]) for c in ("all rows", "replicated", "single"))) for k in pv.index])

# 7 esli testler (agac ogrenicileri + MLP, Ridge haric)
w = rd("e8_esli.csv"); w = w[(w.a != "Ridge") & (w.b != "Ridge")]
body = []
for sub in ("all rows", "replicated", "single"):
    z = w[w.subset == sub]
    body.append("%s & %d & %d & %d & %.2f" % (sub.capitalize().replace("Replicated", "Replicated rows").replace("Single", "Single rows"), len(z), (z.p_boot_holm < .05).sum(), (z.p_nb_holm < .05).sum(), z["diff"].abs().max()))
table("tq_tests.tex", "Significant learner pairs by row set.", "tab:tests", "lrrrr", "Rows & Pairs & Group bootstrap & Corrected $t$ & Largest gap (K)", body)

# 8 temsil
r2 = rd("e2_ozet.csv"); L = ["LightGBM", "ExtraTrees", "MLP", "kNN", "Ridge"]; RP = ["81 descriptors", "element fractions", "both"]
body = []
for m in L:
    z = r2[r2.model == m].set_index("rep"); body.append(mn(m) + " & " + " & ".join("%s & %.2f" % (bf(z.rmse[k], z.rmse), z.share_F[k]) for k in RP))
table("tq_repr.tex", "Error and floor share by input representation.", "tab:repr", "lrrrrrr",
      "Learner & \\multicolumn{2}{c}{81 descriptors} & \\multicolumn{2}{c}{Element fractions} & \\multicolumn{2}{c}{Both} \\\\\n & RMSE$\\downarrow$ & Share & RMSE$\\downarrow$ & Share & RMSE$\\downarrow$ & Share", body)

# 9 kurasyon
c = rd("e5_ayristirma.csv"); RN = {"sd5": "s.d. $\\le5$ K", "sd5/2": "s.d. $\\le5$ or 2 K", "rsd20": "Relative s.d. $\\le20$\\%"}
body = []
for m in ("LightGBM", "XGBoost", "ExtraTrees"):
    for r in c[c.model == m].itertuples(): body.append("%s & %s & %.2f & %.2f & %.2f & %.2f & %+.2f & %d" % (mn(m), RN[r.rule], r.base, r.apparent, r.total_gain, r.easing, r.gain_unfiltered, r.seeds_better_unfiltered))
table("tq_curate.tex", "Curation rules scored on group means.", "tab:curate", "llrrrrrr",
      "Learner & Rule & Base & Curated & Gap & Test easing & Train gain & Better seeds", body, star=False, size="\\footnotesize")

# 10 gurultu rejimi
g6 = rd("e6_ozet.csv"); KP = [0., .5, 1., 2.]; ORD = ["MSE rows", "MSE group", "MAE", "Huber5", "RCN estimated", "RCN oracle"]
NN = {"MSE rows": "Squared error, rows", "MSE group": "Squared error, means", "MAE": "Absolute error", "Huber5": "Huber, 5 K", "RCN estimated": "Replicate weights, estimated", "RCN oracle": "Replicate weights, oracle"}
pr = g6.pivot(index="model", columns="kappa", values="rmse"); pm = g6.pivot(index="model", columns="kappa", values="mae")
table("tq_noise.tex", "Training variants under added label noise.", "tab:noise", "lrrrrrrrr",
      "Training & \\multicolumn{4}{c}{RMSE$\\downarrow$ at $\\kappa$} & \\multicolumn{4}{c}{MAE$\\downarrow$ at $\\kappa$} \\\\\n & 0 & 0.5 & 1 & 2 & 0 & 0.5 & 1 & 2",
      ["%s & %s & %s" % (NN[m], " & ".join(bf(pr[k][m], pr[k]) for k in KP), " & ".join(bf(pm[k][m], pm[k]) for k in KP)) for m in ORD], size="\\footnotesize")

# 10b sabit kayiplar (seed 0-4)
f = pd.read_csv(R + "pilot05_folds.csv"); f = f[f.split == "group"].groupby("model").mean(numeric_only=True)
nm = {"MSE": "Squared error, rows", "grupMSE": "Squared error, group means", "grupMSE_n": "Group means, count weights", "MAE": "Absolute error", "Huber5": "Huber, 5 K", "Huber15": "Huber, 15 K", "artikAgirlik": "Residual variance weights", "RCN": "Replicate variance weights", "RCN-perm": "Replicate weights, shuffled"}
sb = f.loc[list(nm)]
table("tq_loss.tex", "Training targets and losses on unmodified labels.", "tab:loss", "lrrr", "Training variant & RMSE$\\downarrow$ & MAE$\\downarrow$ & RMSE$\\downarrow$, $T_c\\ge77$ K",
      ["%s & %s & %s & %s" % (v, bf(sb.rmse_grup[k], sb.rmse_grup), bf(sb.mae_grup[k], sb.mae_grup), bf(sb.rmse_hi[k], sb.rmse_hi)) for k, v in nm.items()])

# 11 aralik
i = rd("e10_ozet.csv"); NM = {"constant": "Constant", "replicate": "Replicate scaled", "shuffled": "Replicate, shuffled", "residual": "Residual scaled", "CQR": "CQR"}
body = []
for al in (.2, .1, .05):
    z = i[i.alpha == al].set_index("method")
    if body: body.append("\\midrule")
    for k, v in NM.items():
        r = z.loc[k]; body.append("%s & %s & %.3f & %s & %s & %.3f & %.3f & %.3f" % ("%d\\%%" % round(100 * (1 - al)) if k == "constant" else "", v, r.cover, bf(r.width, z.width), bf(r.iscore, z.iscore), r["c_cuprate"], r["c_iron-based"], r["c_other"]))
table("tq_int.tex", "Prediction intervals on unseen compositions.", "tab:int", "llrrrrrr", "Nominal & Method & Coverage & Width$\\downarrow$ & Score$\\downarrow$ & Cuprate & Iron & Other", body, size="\\footnotesize")

# 12 aile disi
h = rd("e11_ozet.csv"); body = []
for fm, lab in (("cuprate", "Cuprates"), ("iron-based", "Iron-based"), ("other", "Other materials")):
    z = h[h.family == fm]
    for j, r in enumerate(z.itertuples()): body.append("%s & %s & %.1f & %.1f & %.1f & %.2f" % (lab if j == 0 else "", mn(r.model), r.rmse, r.rmse_mean, np.sqrt(r.F), r.share))
table("tq_family.tex", "Transfer between families.", "tab:family", "llrrrr", "Held-out family & Learner & RMSE$\\downarrow$ (K) & Mean (K) & $\\sqrt{F}$ (K) & Share", body)

# 13 ayar (varsa)
if os.path.exists(R + "e1_ozet.csv") and len(rd("e1_ozet.csv")) >= 12:
    z = rd("e1_ozet.csv"); p = z.pivot(index="model", columns="cfg"); o = p["rmse"]["tuned"].sort_values().index; v = rd("e1_test.csv").set_index("model")
    pf = lambda x: "$<0.001$" if x < .001 else "%.3f" % x
    table("tq_tuned.tex", "Nested tuning against default settings.", "tab:tuned", "lrrrrrrr",
          "Learner & Default & Tuned & Difference & $p$ & Replicated & Single & $F$ share",
          ["%s & %s & %s & $%+.3f$ [$%+.3f$, $%+.3f$] & %s & %s & %s & %.2f$\\to$%.2f" % (mn(k), bf(p["rmse"]["default"][k], p["rmse"]["default"]), bf(p["rmse"]["tuned"][k], p["rmse"]["tuned"]), v["diff"][k], v.lo[k], v.hi[k], pf(v.p_boot_holm[k]), bf(p["rmse_rep"]["tuned"][k], p["rmse_rep"]["tuned"]), bf(p["rmse_single"]["tuned"][k], p["rmse_single"]["tuned"]), p["share_F"]["default"][k], p["share_F"]["tuned"][k]) for k in o], star=True, size="\\footnotesize")
else: print("E1 yok, tq_tuned yazilmadi")

# SuperCon2 (E16-E17)
if os.path.exists(R + "sc2_e16.csv") and os.path.exists(R + "sc2_e17.csv"):
    a = rd("sc2_e16.csv").set_index("condition"); m = rd("sc2_e17.csv").set_index("model")
    CN = {"paper": "Source paper", "pbin": "Pressure class", "shape_n": "Sample form", "method_n": "Measurement method", "doping_n": "Doping label"}
    pf = lambda x: "$<0.01$" if x < .01 else "%.2f" % x
    body = ["%s & %d & %d & %.1f & %.1f & $%+.3f$ & %.3f & %s" % (CN[k], a.rows[k], a.groups[k], a.sqrtV0[k], a.sqrtV1[k], a.R[k], a.R_null_q99[k], pf(a.p[k])) for k in CN]
    table("tq_sc2cond.tex", "Conditioning on recorded fields in SuperCon2.", "tab:sc2cond", "lrrrrrrr",
          "Condition & Rows & Compositions & Before & After & Reduction & Null 99\\% & $p$", body, size="\\footnotesize")
    body = ["%s & %.2f & %.2f & %.2f & %.2f & %.2f" % (mn(k).replace("ExtraTrees", "Extra trees"), m.rmse[k], m.rmse_rep[k], m.rmse_single[k], m.share_D[k], m.share_F[k]) for k in ("ExtraTrees", "LightGBM", "Training mean")]
    table("tq_sc2learn.tex", "Learners on SuperCon2.", "tab:sc2learn", "lrrrrr",
          "Learner & RMSE$\\downarrow$, all & RMSE$\\downarrow$, replicated & RMSE$\\downarrow$, single & $D$ share & $F$ share", body)

# SuperCon2 cikarim hatasi kontrolleri (E18-E19)
if os.path.exists(R + "sc2_e18.csv") and os.path.exists(R + "sc2_e19.csv"):
    a = rd("sc2_e18.csv").iloc[0]; z = rd("sc2_e19.csv").set_index("item").value; pf = lambda x: "$<0.01$" if x < .01 else "%.3f" % x
    body = ["Shared replicated compositions & %d \\\\ \\quad UCI rows, SuperCon2 rows & %d, %d" % (a.common_compositions, a.uci_rows, a.sc2_rows),
            "Pooled s.d., UCI and SuperCon2 (K) & %.2f, %.2f" % (a.sqrtV_uci, a.sqrtV_sc2),
            "Excess variance in SuperCon2 (K$^2$) & %.0f [%.0f, %.0f]" % (a["diff"], a.diff_lo, a.diff_hi),
            "SuperCon2 records within UCI range $\\pm5$ K & %.3f" % a.share_sc2_within_uci_range_5K,
            "\\midrule",
            "Replicated rows removed by the outlier rule & %d of %d" % (z["removed rows"], z["replicated rows before"]),
            "$F$ after the rule (K$^2$), $\\sqrt{F}$ (K) & %.1f, %.1f" % (z["F"], z["sqrtF"]),
            "$F$ share after the rule, extra trees and LightGBM & %.2f, %.2f" % (z["ExtraTrees share_F"], z["LightGBM share_F"]),
            "Reduction by sample form, $p$ & %.3f, %s" % (z["shape_n R"], pf(z["shape_n p"])),
            "Reduction by pressure class, null 99\\%%, $p$ & %.3f, %.3f, %s" % (z["pbin R"], z["pbin null q99"], pf(z["pbin p"]))]
    table("tq_sc2check.tex", "Checks of extraction errors in SuperCon2.", "tab:sc2check", "lr", "Quantity & Value", body, size="\\footnotesize")

# E21 degismezlik kisitli CNN
if os.path.exists(R + "e21_cnn.csv"):
    c = rd("e21_cnn.csv"); kz = rd("e21_kazanc.csv").set_index(["family", "comp"]); P = c.pivot(index="family", columns="method")
    FN = {"cuprate": "Cuprates", "iron-based": "Iron-based", "other": "Other"}
    body = ["%s & %.1f & %.1f (%d/5) & %.1f (%d/5) & %.1f" % (FN[f], P["rmse"]["ERM"][f], P["rmse"]["VREx"][f], kz.wins[(f, "VREx<ERM")], P["rmse"]["IRM"][f], kz.wins[(f, "IRM<ERM")], P["rmse_mean"]["ERM"][f]) for f in FN]
    table("tq_cnn.tex", "Periodic-table network on held-out families.", "tab:cnn", "lrrrr",
          "Test family & ERM & V-REx & IRMv1 & Training mean", body)

# E20 dagilim tahmini
if os.path.exists(R + "e20_ozet.csv"):
    e = rd("e20_ozet.csv"); k = rd("e20_kazanc.csv"); P = e.pivot(index="method", columns="rows")
    MN20 = {"M1": "Gaussian, constant width", "M2": "Gaussian, input-dependent width", "M3": "Quantile LightGBM", "M4": "Mixture network", "M5": "LightGBM with residual mixture"}
    nl = lambda v: "--" if not np.isfinite(v) else "%.2f" % v
    body = ["%s & %s & %s & %s & %.3f & %.1f & %s & %.2f" % (MN20[m], bf(P["qs19"]["all"][m], P["qs19"]["all"], "%.3f"), bf(P["qs19"]["replicated"][m], P["qs19"]["replicated"], "%.3f"), bf(P["qs19"]["single"][m], P["qs19"]["single"], "%.3f"),
                                                     P["cover90"]["all"][m], P["width90"]["all"][m], nl(P["nll"]["all"][m]), P["rmse"]["all"][m]) for m in MN20]
    table("tq_dist.tex", "Predictive distributions on held-out compositions.", "tab:dist", "lrrrrrrr",
          "Method & \\multicolumn{3}{c}{Quantile score$\\downarrow$} & Coverage & Width$\\downarrow$ & NLL$\\downarrow$ & RMSE$\\downarrow$ \\\\\n & All & Replicated & Single & 90\\% & 90\\% & All & All", body, star=True, size="\\footnotesize")

# E22 tabana gore duzeltilmis beceri (floor_audit)
if os.path.exists(R + "e22_skor.csv"):
    s = rd("e22_skor.csv")
    if os.path.exists(R + "e23_skor.csv"): s = pd.concat([s, rd("e23_skor.csv")], ignore_index=True)
    s = s[s.learner != "Training mean"]
    body = []
    for ds, nm, fe in (("UCI 464", "$T_c$, UCI", "%.1f [%.1f, %.1f]"), ("SuperCon2", "$T_c$, SuperCon2", "%.1f [%.1f, %.1f]"), ("Band gap", "Band gap", "%.2f [%.2f, %.2f]")):
        q = s[s.data == ds].sort_values("mse_rep")
        if q.empty: continue
        if body: body.append("\\midrule")
        for i, r in enumerate(q.itertuples()):
            body.append(("%s & %s & %.2f & %.2f & %.3f & " + fe + " & %.3f & %.3f [%.3f, %.3f]") % (nm if i == 0 else "", mn(r.learner).replace("ExtraTrees", "Extra trees"), r.rmse_rep, r.rmse_ceiling, r.share_D, r.E, r.E_lo, r.E_hi, r.S, r.S_D, r.S_D_lo, r.S_D_hi))
    table("tq_skill.tex", "Floor-adjusted audit on replicated rows.", "tab:skill", "llrrrrrr",
          "Data & Learner & RMSE$\\downarrow$ & $\\sqrt{D}$ & $D$ share & $E\\downarrow$ & $S\\uparrow$ & $S_D\\uparrow$", body, star=True, size="\\footnotesize\\setlength{\\tabcolsep}{4pt}")
