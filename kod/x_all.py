"""X1-X3, X5-X7 (ai_md/14): cebirsel ozdeslikler, ayni populasyon (tekrarli satirlar), eslestirilmis grup bootstrap, gozlenen iliski.
Yeni egitim yok; mevcut out-of-fold tahminleri kullanilir. Tohum 20261203."""
import json, os, numpy as np, pandas as pd
from scipy.stats import spearmanr
import os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") + "/"
B = ROOT
R = B + "results/"
OUT = B + "results/"
SEED = 20261203
NBOOT = 2000

def load_uci():
    d = pd.read_csv(B + "dataset/superconductivity_464/train.csv")
    X = d.iloc[:, :-1].to_numpy(float); y = d.critical_temp.to_numpy(float)
    g = pd.factorize(pd.Series([tuple(r) for r in np.round(X, 4)]))[0]
    ML = ("LightGBM", "XGBoost", "CatBoost", "RandomForest", "ExtraTrees", "MLP", "Ridge")
    P = {m: [np.load(R + "final05_oof/%s_group_%d.npz" % (m, s))["p"] for s in range(5)] for m in ML}
    return y, g, P

def load_sc2():
    d = pd.read_csv(R + "sc2_temiz.csv"); y = d.tc.to_numpy(float); g = pd.factorize(d.comp)[0]
    P = {m: [np.load(R + "e22_sc2_oof/%s_%d.npy" % (m, s)) for s in range(5)] for m in ("LightGBM", "ExtraTrees")}
    return y, g, P

def load_gap():
    import gzip
    from pymatgen.core import Composition
    j = json.load(gzip.open(B + "dataset/expt_gap_zhuo/expt_gap.json.gz")); d = pd.DataFrame(j["data"], columns=j["columns"])
    def key(f):
        c = Composition(f).fractional_composition
        fr = {str(e): round(a, 3) for e, a in c.items()}
        return " ".join("%s%g" % (e, fr[e]) for e in sorted(fr))
    k = [key(f) for f in d.formula]; y = d["gap expt"].to_numpy(float); g = pd.factorize(pd.Series(k))[0]
    P = {m: [np.load(R + "e23_oof/%s_%d.npy" % (m, s)) for s in range(5)] for m in ("LightGBM", "ExtraTrees")}
    return y, g, P

def prep(y, g, P):
    n_all = np.bincount(g); rep = n_all[g] > 1
    idx = np.nonzero(rep)[0]; gr = pd.factorize(g[idx])[0]; yr = y[idx]
    ng = np.bincount(gr).astype(float); sy = np.bincount(gr, yr); syy = np.bincount(gr, yr ** 2)
    mu = sy / ng; SS = np.bincount(gr, (yr - mu[gr]) ** 2)  # kararli iki gecisli grup ici kareler toplami
    se = {m: np.mean([(p[idx] - yr) ** 2 for p in ps], axis=0) for m, ps in P.items()}  # 5 tohum ortalama kare hata
    se_g = {m: np.bincount(gr, s) for m, s in se.items()}
    return dict(y=yr, gr=gr, n=ng, sy=sy, syy=syy, SS=SS, se=se, se_g=se_g, N=len(yr))

def quantities(n, SS, sy, syy, se_g):
    N = n.sum(); v = SS / (n - 1); mp = (n * (n - 1) / 2).sum(); pn = n * (n - 1)
    D = SS.sum() / N; F = (n * v).sum() / N; pooled = SS.sum() / (n - 1).sum()
    K2m = (n * SS).sum() / (2 * mp); K2m1 = (n * SS).sum() / (2 * (mp - 1))
    var = syy.sum() / N - (sy.sum() / N) ** 2
    q = dict(D=D, F=F, pooled=pooled, K=K2m1, K2m=K2m, KminusF=K2m1 - F, KoverF=K2m1 / F, var_rep=var,
             R2_D=1 - D / var, R2_F=1 - F / var, R2_K=1 - K2m1 / var, R2real_F=1 - 2 * F / var, R2real_K=1 - 2 * K2m1 / var)
    for m, s in se_g.items():
        mse = s.sum() / N
        q["MSE_" + m] = mse; q["E_" + m] = mse - D; q["R2_" + m] = 1 - mse / var; q["Dshare_" + m] = D / mse; q["Fshare_" + m] = F / mse
    return q

def run(name, y, g, P, checks):
    p = prep(y, g, P); n, SS, sy, syy, se_g = p["n"], p["SS"], p["sy"], p["syy"], p["se_g"]
    out = dict(name=name, rows_rep=int(p["N"]), groups_rep=int(len(n)), rows_all=int(len(y)), groups_all=int(g.max() + 1))
    # X1 ozdeslikler
    yr, gr = p["y"], p["gr"]
    pair = np.zeros(len(n))
    order = np.argsort(gr, kind="stable"); ys = yr[order]; start = np.concatenate([[0], np.cumsum(n.astype(int))])
    maxrel = 0.0
    for k in range(len(n)):
        a = ys[start[k]:start[k + 1]]; diff = a[:, None] - a[None, :]; ps = (np.triu(diff, 1) ** 2).sum()
        maxrel = max(maxrel, abs(ps - n[k] * SS[k]) / (1.0 + ps))
    mp = (n * (n - 1) / 2).sum()
    q0 = quantities(n, SS, sy, syy, se_g)
    out["identities"] = dict(max_rel_err_pairsum_vs_nSS=float(maxrel), K2m_vs_weighted=float(abs(q0["K2m"] - (n * (n - 1) * (SS / (n - 1))).sum() / (n * (n - 1)).sum())),
                             ratio_K2m1_over_K2m=float(q0["K"] / q0["K2m"]), m_over_m_minus_1=float(mp / (mp - 1)), pairs_m=int(mp))
    # her ogrenici: MSE = D + E, E >= 0 kontrolu (grup ortalamasi tahmini E=0 olurdu; ogrenicinin E >= 0 olmasi bilesim ici sabit tahminle ilgili)
    out["alignment_rmse_rep"] = {m: float(np.sqrt(q0["MSE_" + m])) for m in P}
    out["point"] = q0
    # X5 gozlenen iliski
    v = SS / (n - 1); s2pos = v > 0
    rho = spearmanr(n, v).statistic
    sl = np.polyfit(np.log(n[s2pos]), np.log(v[s2pos]), 1)[0]
    pn = n * (n - 1); top = np.argsort(-(pn * v))[:10]
    out["relation"] = dict(mean_n=float(n.mean()), max_n=int(n.max()), share_groups_s2_zero=float(1 - s2pos.mean()), spearman_n_s2=float(rho), loglog_slope=float(sl),
                           top10_pair_share=float(pn[top].sum() / pn.sum()), top10_row_share=float(n[top].sum() / n.sum()),
                           mean_s2_n0=float(v.mean()), mean_s2_n1=float((n * v).sum() / n.sum()), mean_s2_n2=float((n ** 2 * v).sum() / (n ** 2).sum()))
    # X3 eslestirilmis grup bootstrap (ayni ornek tum nicelikler)
    rng = np.random.default_rng(SEED); G = len(n); rec = {}
    for _ in range(NBOOT):
        pick = rng.integers(0, G, G)
        q = quantities(n[pick], SS[pick], sy[pick], syy[pick], {m: s[pick] for m, s in se_g.items()})
        for k_, v_ in q.items(): rec.setdefault(k_, []).append(v_)
    out["boot95"] = {k_: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] for k_, a in rec.items()}
    out["boot_frac_K_gt_F"] = float(np.mean(np.array(rec["KminusF"]) > 0))
    # Spearman bootstrap
    rh = []
    for _ in range(500):
        pick = rng.integers(0, G, G); rh.append(spearmanr(n[pick], (SS / (n - 1))[pick]).statistic)
    out["relation"]["spearman_ci"] = [float(np.nanpercentile(rh, 2.5)), float(np.nanpercentile(rh, 97.5))]
    for m, val in checks.items(): out.setdefault("alignment_expected", {})[m] = val
    return out

res = {}
y, g, P = load_uci()
res["UCI"] = run("UCI 464", y, g, P, {"XGBoost": 9.78, "LightGBM": 9.69, "ExtraTrees": 10.06, "CatBoost": 9.55, "RandomForest": 9.72, "MLP": 10.02, "Ridge": 16.95})
y, g, P = load_sc2()
res["SC2"] = run("SuperCon2", y, g, P, {"ExtraTrees": 29.95, "LightGBM": 30.38})
y, g, P = load_gap()
res["GAP"] = run("Band gap", y, g, P, {"LightGBM": 1.03, "ExtraTrees": 1.45})
json.dump(res, open(OUT + "x_all.json", "w"), indent=1)
for k, r in res.items():
    q = r["point"]; b = r["boot95"]
    print("\n===", r["name"], "| tekrarli satir", r["rows_rep"], "grup", r["groups_rep"], "| tum satir", r["rows_all"])
    print(" ozdeslikler:", {a: float("%.3g" % v) for a, v in r["identities"].items()})
    print(" hizalama RMSE_rep:", {m: round(v, 3) for m, v in r["alignment_rmse_rep"].items()}, "| makale:", r["alignment_expected"])
    for nm in ("D", "F", "pooled", "K", "KminusF", "KoverF", "var_rep", "R2_D", "R2_F", "R2_K", "R2real_F", "R2real_K"):
        print("  %-9s %9.4f  [%9.4f, %9.4f]" % (nm, q[nm], b[nm][0], b[nm][1]))
    for m in r["alignment_rmse_rep"]:
        print("  %-12s MSE %8.4f [%8.4f, %8.4f]  R2_rep %.4f [%.4f, %.4f]  E %8.4f [%8.4f, %8.4f]  D/MSE %.3f F/MSE %.3f" % (
            m, q["MSE_" + m], *b["MSE_" + m], q["R2_" + m], *b["R2_" + m], q["E_" + m], *b["E_" + m], q["Dshare_" + m], q["Fshare_" + m]))
    print(" iliski:", {a: (round(v, 4) if isinstance(v, float) else v) for a, v in r["relation"].items()}, "| P(K>F) bootstrap:", r["boot_frac_K_gt_F"])
