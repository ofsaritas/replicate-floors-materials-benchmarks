"""Elsevier surumu icin makrolar, tablolar ve sekil: tum yeni sayilar elsevier/results/*.json'dan uretilir (elle sayi yazilmaz)."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") + "/"
os.makedirs(B + "tex", exist_ok=True)
a = json.load(open(B + "results/x_all.json")); s = json.load(open(B + "results/x_sim.json")); dk = json.load(open(B + "results/dsc_ek.json"))
U, S2, G = a["UCI"], a["SC2"], a["GAP"]
def f(x, n=2): return ("%." + str(n) + "f") % x
M = []
def mac(name, val): M.append("\\newcommand{\\%s}{%s}" % (name, val))
def pct(x, n=0): return f(100 * x, n)
for key, r, nd in (("uci", U, 2), ("sct", S2, 1), ("gap", G, 4)):
    p, b = r["point"], r["boot95"]
    for q in ("D", "F", "pooled", "K"):
        mac(key + q, f(p[q], nd)); mac(key + q + "lo", f(b[q][0], nd)); mac(key + q + "hi", f(b[q][1], nd))
    mac(key + "KF", f(p["KoverF"], 2)); mac(key + "KFlo", f(b["KoverF"][0], 2)); mac(key + "KFhi", f(b["KoverF"][1], 2))
    mac(key + "KmF", f(p["KminusF"], nd)); mac(key + "KmFlo", f(b["KminusF"][0], nd)); mac(key + "KmFhi", f(b["KminusF"][1], nd))
    mac(key + "pairs", "%d" % r["identities"]["pairs_m"]); mac(key + "groups", "%d" % r["groups_rep"]); mac(key + "rows", "%d" % r["rows_rep"])
    for q, nm in (("R2_D", "RD"), ("R2_F", "RF"), ("R2_K", "RK"), ("R2real_F", "RrF"), ("R2real_K", "RrK")):
        mac(key + nm, f(p[q], 3)); mac(key + nm + "lo", f(b[q][0], 3)); mac(key + nm + "hi", f(b[q][1], 3))
    mac(key + "varrep", f(p["var_rep"], 1 if key != "gap" else 2))
    rel = r["relation"]; mac(key + "rho", f(rel["spearman_n_s2"], 2)); mac(key + "rholo", f(rel["spearman_ci"][0], 2)); mac(key + "rhohi", f(rel["spearman_ci"][1], 2))
    mac(key + "toppair", pct(rel["top10_pair_share"])); mac(key + "toprow", pct(rel["top10_row_share"])); mac(key + "maxn", "%d" % rel["max_n"]); mac(key + "meann", f(rel["mean_n"], 1))
    mac(key + "pKgtF", f(r["boot_frac_K_gt_F"], 3))
    mac(key + "KmFpct", f(100 * r["boot_frac_K_gt_F"], 1)); mac(key + "pKltFpct", f(100 * (1 - r["boot_frac_K_gt_F"]), 1))
    mac(key + "weightzero", f(rel["mean_s2_n0"], nd)); mac(key + "weightone", f(rel["mean_s2_n1"], nd)); mac(key + "weighttwo", f(rel["mean_s2_n2"], nd))
uc = [m for m in U["alignment_rmse_rep"] if m != "Ridge"]
r2 = {m: U["point"]["R2_" + m] for m in uc}
mac("uciRlmin", f(min(r2.values()), 3)); mac("uciRlmax", f(max(r2.values()), 3))
mac("ucierange", "%s to %s" % (f(min(U["point"]["E_" + m] for m in uc), 1), f(max(U["point"]["E_" + m] for m in uc), 1)))
mac("ucidsharelo", pct(min(U["point"]["Dshare_" + m] for m in uc))); mac("ucidsharehi", pct(max(U["point"]["Dshare_" + m] for m in uc)))
for m in ("LightGBM", "ExtraTrees"):
    mac("sct" + m + "R", f(S2["point"]["R2_" + m], 3)); mac("gap" + m + "R", f(G["point"]["R2_" + m], 3))
# simulasyon
mac("simUciHalf", "%+.0f" % s["bias"]["UCI|0.5"]["kramer"]["T_row"]["bias"]); mac("simUciSev", "%+.0f" % s["bias"]["UCI|0.7"]["kramer"]["T_row"]["bias"])
mac("simUciQ", "%+.0f" % s["bias"]["UCI|0.25"]["kramer"]["T_row"]["bias"]); mac("simGapQ", "%+.0f" % s["bias"]["GAP|0.25"]["kramer"]["T_row"]["bias"]); mac("simScQ", "%+.0f" % s["bias"]["SC2|0.25"]["kramer"]["T_row"]["bias"])
mac("simFmax", f(max(abs(v["F"]["T_row"]["bias"]) for v in s["bias"].values()), 1))
mac("simKpairmax", f(max(abs(v["kramer"]["T_pair"]["bias"]) for v in s["bias"].values()), 1))
cov3 = [v for k, v in s["coverage"].items() if k.endswith("df3") and "beta0.0" in k]
mac("covthreelo", f(min(min(c["F"]["T_row"], c["kramer"]["T_row"]) for c in cov3), 2)); mac("covthreehi", f(max(max(c["F"]["T_row"], c["kramer"]["T_row"]) for c in cov3), 2))
covn = [v for k, v in s["coverage"].items() if k.endswith("dfNone") and "beta0.0" in k]
mac("covnormlo", f(min(min(c["F"]["T_row"], c["kramer"]["T_row"]) for c in covn), 2)); mac("covnormhi", f(max(max(c["F"]["T_row"], c["kramer"]["T_row"]) for c in covn), 2))
# 3DSC
o = dk["F_difference"]
mac("dscRawC", f(o["point"]["raw_common"], 1)); mac("dscRawN", f(o["point"]["raw_non"], 1)); mac("dscStdC", f(o["point"]["std_common"], 1)); mac("dscStdN", f(o["point"]["std_non"], 1))
for nm, k in (("RawDiff", "raw_diff"), ("StdDiff", "std_diff")):
    mac("dsc" + nm, f(o[k], 1)); mac("dsc" + nm + "lo", f(o[k + "_ci"][0], 1)); mac("dsc" + nm + "hi", f(o[k + "_ci"][1], 1))
for nm, k in (("RawRatio", "raw_ratio"), ("StdRatio", "std_ratio")):
    mac("dsc" + nm, f(o[k], 2)); mac("dsc" + nm + "lo", f(o[k + "_ci"][0], 2)); mac("dsc" + nm + "hi", f(o[k + "_ci"][1], 2))
mh = dk["mantel_haenszel_sd_gt5"]; mac("dscMH", f(mh["OR"], 2)); mac("dscMHlo", f(mh["ci"][0], 2)); mac("dscMHhi", f(mh["ci"][1], 2)); mac("dscCrude", f(mh["crude_OR"], 2))
cu = dk["counting_units"]; mac("dscCommon", "%d" % cu["ortak benzersiz 3-ondalik bilesim"]); mac("dscRepRows", "%d" % cu["UCI tekrarli satir (ortak)"]); mac("dscRepGroups", "%d" % cu["UCI tekrarli grup (ortak)"]); mac("dscRows", "%d" % cu["3DSC satir"])
open(B + "tex/auto_numbers.tex", "w", encoding="utf8").write("% uretildi: elsevier/kod/gen_elsevier.py\n" + "\n".join(M) + "\n")

# ----- tablolar
def row_ci(r, q, nd): return "%s [%s, %s]" % (f(r["point"][q], nd), f(r["boot95"][q][0], nd), f(r["boot95"][q][1], nd))
T = ["\\begin{table}[t]", "\\centering", "\\caption{Estimators on replicated rows with paired group bootstrap intervals.}\\label{tab:est}", "\\footnotesize\\setlength{\\tabcolsep}{4pt}",
     "\\begin{tabular}{lccc}", "\\toprule", "Quantity & UCI ($\\mathrm{K}^2$) & SuperCon2 ($\\mathrm{K}^2$) & Band gap ($\\mathrm{eV}^2$) \\\\", "\\midrule",
     "Replicated groups & %d & %d & %d \\\\" % (U["groups_rep"], S2["groups_rep"], G["groups_rep"])]
for q, lab, nds in (("D", "Bound $D$", (2, 1, 4)), ("F", "Row-weighted floor $F$", (2, 1, 4)), ("pooled", "Pooled variance $P$", (2, 1, 4)), ("K", "Pair-based $K$", (2, 1, 4)), ("KminusF", "$K-F$", (2, 1, 4)), ("KoverF", "$K/F$", (2, 2, 2))):
    T.append("%s & %s & %s & %s \\\\" % (lab, *[row_ci(r, q, nd) for r, nd in zip((U, S2, G), nds)]))
T += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(B + "tex/tq_est.tex", "w", encoding="utf8").write("\n".join(T) + "\n")
def best_worst(r):
    ms = [m for m in r["alignment_rmse_rep"] if m != "Ridge"]; sc = {m: r["point"]["R2_" + m] for m in ms}
    return max(sc, key=sc.get), min(sc, key=sc.get)
T = ["\\begin{table}[t]", "\\centering", "\\caption{Ceilings and learners on replicated rows only.}\\label{tab:r2}", "\\footnotesize\\setlength{\\tabcolsep}{4pt}",
     "\\begin{tabular}{lccc}", "\\toprule", "Coefficient of determination & UCI & SuperCon2 & Band gap \\\\", "\\midrule"]
for q, lab in (("R2_D", "Ceiling $1-D/\\mathrm{Var}_r$"), ("R2_F", "Bound from $F$"), ("R2real_F", "Realistic bound from $F$"), ("R2real_K", "Realistic bound from $K$")):
    T.append("%s & %s \\\\" % (lab, " & ".join(row_ci(r, q, 3) for r in (U, S2, G))))
for idx, lab in ((0, "Best learner"), (1, "Worst nonlinear learner")):
    cells = []
    for r in (U, S2, G):
        m = best_worst(r)[idx]; cells.append(row_ci(r, "R2_" + m, 3))
    T.append("%s & %s \\\\" % (lab, " & ".join(cells)))
nm_ = lambda m: {"ExtraTrees": "extra trees", "RandomForest": "random forest"}.get(m, m)
print("best/worst:", [(best_worst(r)) for r in (U, S2, G)])
T += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(B + "tex/tq_r2.tex", "w", encoding="utf8").write("\n".join(T) + "\n")
T = ["\\begin{table}[t]", "\\centering", "\\caption{Relative bias of the pair-based estimator for the row-weighted target.}\\label{tab:simbeta}", "\\footnotesize",
     "\\begin{tabular}{lrrrr}", "\\toprule", "Exponent $\\beta$ & UCI sizes & SuperCon2 sizes & Band gap sizes & $F$, largest $|$bias$|$ \\\\", "\\midrule"]
for beta in ("0.0", "0.25", "0.5", "0.7", "1.0", "1.5"):
    fm = max(abs(s["bias"]["%s|%s" % (d, beta)]["F"]["T_row"]["bias"]) for d in ("UCI", "SC2", "GAP"))
    T.append("%s & %+.1f\\%% & %+.1f\\%% & %+.1f\\%% & %s\\%% \\\\" % (beta, *[s["bias"]["%s|%s" % (d, beta)]["kramer"]["T_row"]["bias"] for d in ("UCI", "SC2", "GAP")], f(fm, 1)))
T += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(B + "tex/tq_simbeta.tex", "w", encoding="utf8").write("\n".join(T) + "\n")
T = ["\\begin{table}[t]", "\\centering", "\\caption{Coverage of 95 percent group bootstrap intervals for the floor.}\\label{tab:cov}", "\\footnotesize\\setlength{\\tabcolsep}{3pt}",
     "\\begin{tabular}{llrrrr}", "\\toprule", "Sizes & Rows & $F$ for $T_{\\mathrm{row}}$ & $K$ for $T_{\\mathrm{pair}}$ & $F$ for $T_{\\mathrm{pair}}$ & $K$ for $T_{\\mathrm{row}}$ \\\\", "\\midrule"]
for d, nm in (("UCI", "UCI"), ("SC2", "SuperCon2"), ("GAP", "Band gap")):
    for df, lab in (("df3", "$t_3$"), ("df10", "$t_{10}$"), ("dfNone", "normal")):
        for beta in ("beta0.0", "beta0.7"):
            c = s["coverage"]["%s|%s|%s" % (d, beta, df)]
            if beta == "beta0.0": T.append("%s & %s, $\\beta=0$ & %s & %s & %s & %s \\\\" % (nm if df == "df3" else "", lab, f(c["F"]["T_row"], 2), f(c["kramer"]["T_pair"], 2), f(c["F"]["T_pair"], 2), f(c["kramer"]["T_row"], 2)))
            else: T.append(" & %s, $\\beta=0.7$ & %s & %s & %s & %s \\\\" % (lab, f(c["F"]["T_row"], 2), f(c["kramer"]["T_pair"], 2), f(c["F"]["T_pair"], 2), f(c["kramer"]["T_row"], 2)))
T += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(B + "tex/tq_cov.tex", "w", encoding="utf8").write("\n".join(T) + "\n")
T = ["\\begin{table}[t]", "\\centering", "\\caption{Floor on replicated UCI rows by presence in 3DSC.}\\label{tab:dsc}", "\\scriptsize\\setlength{\\tabcolsep}{2pt}",
     "\\begin{tabular}{lrrr}", "\\toprule", "Floor $F$ ($\\mathrm{K}^2$) & In 3DSC & Not in 3DSC & Difference \\\\", "\\midrule",
     "Raw & %s [%s, %s] & %s [%s, %s] & %s [%s, %s] \\\\" % (f(o["point"]["raw_common"], 1), *[f(x, 1) for x in o["ci_common_raw"]], f(o["point"]["raw_non"], 1), *[f(x, 1) for x in o["ci_non_raw"]], f(o["raw_diff"], 1), *[f(x, 1) for x in o["raw_diff_ci"]]),
     "Family standardised & %s [%s, %s] & %s [%s, %s] & %s [%s, %s] \\\\" % (f(o["point"]["std_common"], 1), *[f(x, 1) for x in o["ci_common_std"]], f(o["point"]["std_non"], 1), *[f(x, 1) for x in o["ci_non_std"]], f(o["std_diff"], 1), *[f(x, 1) for x in o["std_diff_ci"]]),
     "\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(B + "tex/tq_dsc.tex", "w", encoding="utf8").write("\n".join(T) + "\n")

# ----- sekil: tahminci duyarliligi
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
cols = {"UCI": "#2a7bd8", "SC2": "#e8672a", "GAP": "#1aa57b"}; mk = {"UCI": "o", "SC2": "s", "GAP": "^"}
bet = [0.0, 0.25, 0.5, 0.7, 1.0, 1.5]
for d, nm in (("UCI", "UCI"), ("SC2", "SuperCon2"), ("GAP", "Band gap")):
    ax[0].plot(bet, [s["bias"]["%s|%s" % (d, b)]["kramer"]["T_row"]["bias"] for b in map(str, bet)], marker=mk[d], color=cols[d], label=nm, lw=1.8, ms=5)
ax[0].plot(bet, [max(abs(s["bias"]["%s|%s" % (d, b)]["F"]["T_row"]["bias"]) for d in ("UCI", "SC2", "GAP")) for b in map(str, bet)], "k--", lw=1.2, label="$F$ (largest $|$bias$|$)")
ax[0].set_xlabel("Exponent $\\beta$ of variance on group size"); ax[0].set_ylabel("Bias of $K$ for row-weighted target (%)"); ax[0].set_title("(a) Pair-based estimator bias", loc="left", fontsize=9); ax[0].legend(frameon=False, fontsize=7)
dfs = ["df3", "df5", "df10", "dfNone"]; xl = ["$t_3$", "$t_5$", "$t_{10}$", "normal"]
for d, nm in (("UCI", "UCI"), ("SC2", "SuperCon2"), ("GAP", "Band gap")):
    ax[1].plot(range(4), [s["coverage"]["%s|beta0.0|%s" % (d, k)]["F"]["T_row"] for k in dfs], marker=mk[d], color=cols[d], lw=1.8, ms=5, label=nm)
ax[1].axhline(0.95, color="gray", lw=1, ls="--"); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(xl); ax[1].set_ylim(0.6, 1.02)
ax[1].set_xlabel("Row distribution"); ax[1].set_ylabel("Coverage of 95% interval for $F$"); ax[1].set_title("(b) Bootstrap coverage", loc="left", fontsize=9)
for a_ in ax: a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False)
fig.tight_layout(); fig.savefig(B + "tex/fig_estimator.pdf"); print("macro", len(M), "tablo ve sekil uretildi")
