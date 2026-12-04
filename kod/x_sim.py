"""X4 (ai_md/14): varyans-grup buyuklugu iliskisinin kuvvetine duyarlilik simulasyonu ve agir kuyruk kapsamasi. Tohum 20261203."""
import json, numpy as np, pandas as pd
import os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") + "/"
B = ROOT
rng = np.random.default_rng(20261203)

def sizes_from(y, g):
    c = np.bincount(g); return c[c > 1]
import sys
sys.path.insert(0, B + "kod")
d = pd.read_csv(B + "dataset/superconductivity_464/train.csv"); X = d.iloc[:, :-1].to_numpy(float)
g_uci = pd.factorize(pd.Series([tuple(r) for r in np.round(X, 4)]))[0]
s2 = pd.read_csv(B + "results/sc2_temiz.csv"); g_sc2 = pd.factorize(s2.comp)[0]
import gzip
from pymatgen.core import Composition
j = json.load(gzip.open(B + "dataset/expt_gap_zhuo/expt_gap.json.gz")); zz = pd.DataFrame(j["data"], columns=j["columns"])
def key3(f):
    fr = {str(e): round(a, 3) for e, a in Composition(f).fractional_composition.items()}
    return " ".join("%s%g" % (e, fr[e]) for e in sorted(fr))
g_gap = pd.factorize(pd.Series([key3(f) for f in zz.formula]))[0]
DIST = {"UCI": sizes_from(None, g_uci), "SC2": sizes_from(None, g_sc2), "GAP": sizes_from(None, g_gap)}
GROUPS = {"UCI": 2422, "SC2": 1193, "GAP": 465}

def est(n, ss):
    v = ss / (n - 1); mp = (n * (n - 1) / 2).sum()
    return dict(kramer=(n * ss).sum() / (2 * (mp - 1)), F=(n * v).sum() / n.sum(), pooled=ss.sum() / (n - 1).sum(), D=ss.sum() / n.sum())
def targets(n, s2):
    return dict(T_row=(n * s2).sum() / n.sum(), T_pair=(n * (n - 1) * s2).sum() / (n * (n - 1)).sum(), T_group=s2.mean())
def draw(dist, beta, T0=62.0):
    n = rng.choice(DIST[dist], GROUPS[dist]).astype(float)
    c = T0 * n.sum() / (n ** (1 + beta)).sum(); return n, c * n ** beta
def ss_normal(n, s2): return s2 * rng.chisquare(n - 1)
def ss_t(n, s2, df):
    gi = np.repeat(np.arange(len(n)), n.astype(int)); e = rng.standard_t(df, gi.size) / np.sqrt(df / (df - 2)); yy = np.sqrt(s2)[gi] * e
    m = np.bincount(gi, yy) / n; return np.bincount(gi, (yy - m[gi]) ** 2)
BETAS = (0.0, 0.25, 0.5, 0.7, 1.0, 1.5); NREP = 300
out = {"bias": {}, "coverage": {}}
print("YANLILIK (%) ve bagil RMSE (%) hedef T_satir; tahminciler: Kramer / F / havuz / D  (300 veri seti, normal satirlar)")
for dist in DIST:
    for beta in BETAS:
        rec = {e: {t: [] for t in ("T_row", "T_pair", "T_group")} for e in ("kramer", "F", "pooled", "D")}
        for _ in range(NREP):
            n, s2_ = draw(dist, beta); e = est(n, ss_normal(n, s2_)); T = targets(n, s2_)
            for en, ev in e.items():
                for tn, tv in T.items(): rec[en][tn].append(ev / tv - 1)
        r = {en: {tn: dict(bias=100 * float(np.mean(a)), rmse=100 * float(np.sqrt(np.mean(np.square(a))))) for tn, a in dd.items()} for en, dd in rec.items()}
        out["bias"]["%s|%s" % (dist, beta)] = r
        print("%-3s beta %-4s | bias vs T_row: K %7.1f F %6.1f P %6.1f D %6.1f | vs T_pair: K %6.1f F %6.1f | vs T_grup: K %7.1f F %7.1f | rmse T_row: K %6.1f F %5.1f" % (
            dist, beta, *[r[e]["T_row"]["bias"] for e in ("kramer", "F", "pooled", "D")], r["kramer"]["T_pair"]["bias"], r["F"]["T_pair"]["bias"], r["kramer"]["T_group"]["bias"], r["F"]["T_group"]["bias"], r["kramer"]["T_row"]["rmse"], r["F"]["T_row"]["rmse"]))
print("\nKAPSAMA (%95 grup bootstrap), agir kuyruk t(df): 150 veri seti x 400 bootstrap")
NC, NB = 150, 400
for dist in DIST:
    for beta in (0.0, 0.7):
        for df in (3, 5, 10, None):
            cov = {en: {"T_row": 0, "T_pair": 0} for en in ("F", "kramer")}
            for _ in range(NC):
                n, s2_ = draw(dist, beta); ss = ss_normal(n, s2_) if df is None else ss_t(n, s2_, df); T = targets(n, s2_)
                bs = {en: [] for en in cov}
                G = len(n)
                for _b in range(NB):
                    pick = rng.integers(0, G, G); e = est(n[pick], ss[pick])
                    for en in bs: bs[en].append(e[en])
                for en in cov:
                    lo, hi = np.percentile(bs[en], [2.5, 97.5])
                    for tn in cov[en]: cov[en][tn] += int(lo <= T[tn] <= hi)
            key = "%s|beta%s|df%s" % (dist, beta, df)
            out["coverage"][key] = {en: {tn: x / NC for tn, x in dd.items()} for en, dd in cov.items()}
            print("%-3s beta %.1f df %-4s | F: T_row %.2f T_pair %.2f | Kramer: T_row %.2f T_pair %.2f" % (dist, beta, df, cov["F"]["T_row"] / NC, cov["F"]["T_pair"] / NC, cov["kramer"]["T_row"] / NC, cov["kramer"]["T_pair"] / NC))
json.dump(out, open(B + "results/x_sim.json", "w"), indent=1)
