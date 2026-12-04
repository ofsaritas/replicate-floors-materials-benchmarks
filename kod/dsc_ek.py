"""A4: UCI x 3DSC. Sayim birimleri, ham ve standardize F farki bootstrap araliklari, dahil olma olasiligi ile bilesim ici sd iliskisi.
Kesifsel; nedensel degil. Tohum 20261203."""
import json, warnings, numpy as np, pandas as pd
from pymatgen.core import Composition
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
import os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") + "/"
B = ROOT
rng = np.random.default_rng(20261203)
d = pd.read_csv(B + "dataset/superconductivity_464/train.csv"); um = pd.read_csv(B + "dataset/superconductivity_464/unique_m.csv")
X = d.iloc[:, :-1].to_numpy(float); y = d.critical_temp.to_numpy(float)
g = pd.factorize(pd.Series([tuple(r) for r in np.round(X, 4)]))[0]
EL = [c for c in um.columns if c not in ("critical_temp", "material")]
A = um[EL].to_numpy(float); N = A / A.sum(1, keepdims=True)
cnt = np.bincount(g); rep = cnt[g] > 1
def kf(fr): return " ".join("%s%g" % (e, round(v, 3)) for e, v in sorted(fr.items()) if round(v, 3) > 0)
ukey = np.array([kf({EL[j]: N[i, j] for j in np.nonzero(N[i])[0]}) for i in range(len(N))])
def fam_of(el):
    if "Cu" in el and "O" in el: return "cuprate"
    if "Fe" in el and any(x in el for x in ("As", "Se", "P", "Te", "S")): return "iron-based"
    return "other"
fam = np.array([fam_of({EL[j] for j in np.nonzero(A[i])[0]}) for i in range(len(A))])
t = pd.read_csv(B + "dataset/3dsc_mp/3DSC_MP.csv", comment="#", low_memory=False)
t["key"] = [kf({str(e): a for e, a in Composition(f).fractional_composition.items()}) for f in t.formula_sc]
tkeys = set(t.key); inc = np.isin(ukey, list(tkeys))
out = {}
# --- sayim birimleri
cu = {"UCI satir": len(y), "UCI tanimlayici grubu": int(g.max() + 1), "UCI benzersiz 3-ondalik bilesim": int(len(set(ukey))), "UCI tekrarli satir": int(rep.sum()), "UCI tekrarli grup": int((cnt > 1).sum()),
      "3DSC satir": len(t), "3DSC benzersiz formula_sc": int(t.formula_sc.nunique()), "3DSC benzersiz 3-ondalik bilesim": int(t.key.nunique()),
      "ortak benzersiz 3-ondalik bilesim": int(len(set(ukey) & tkeys)), "UCI satir (ortak bilesim)": int(inc.sum()), "UCI tanimlayici grubu (ortak)": int(len(set(g[inc]))),
      "UCI tekrarli grup (ortak)": int(len(set(g[inc & rep]))), "UCI tekrarli satir (ortak)": int((inc & rep).sum()), "3DSC satir (ortak bilesim)": int(t.key.isin(set(ukey)).sum())}
out["counting_units"] = cu
for k, v in cu.items(): print("%-42s %d" % (k, v))
# --- grup tablosu
grp = pd.DataFrame({"g": g, "y": y, "inc": inc, "fam": fam}).groupby("g").agg(n=("y", "size"), m=("y", "mean"), sd=("y", "std"), inc=("inc", "max"), fam=("fam", "first")).reset_index()
rg = grp[grp.n > 1].copy()
# --- F farki: ham ve standardize, bootstrap (iki kume ayri gruplardan)
def grp_stats(idx_rows):
    k = pd.factorize(g[idx_rows])[0]; yy = y[idx_rows]; c = np.bincount(k); m = np.bincount(k, yy) / c; ss = np.bincount(k, (yy - m[k]) ** 2)
    return c.astype(float), ss
def F_of(c, ss): return (c * ss / (c - 1)).sum() / c.sum()
sets = {}
for nm, msk in (("ortak", inc), ("ortak_degil", ~inc)):
    sets[nm] = {}
    for f in ("cuprate", "iron-based", "other"):
        idx = np.nonzero(msk & rep & (fam == f))[0]; sets[nm][f] = grp_stats(idx)
W = {f: float(((fam == f) & rep).sum() / rep.sum()) for f in ("cuprate", "iron-based", "other")}
def F_raw(nm, pick=None):
    c = np.concatenate([sets[nm][f][0] if pick is None else sets[nm][f][0][pick[f]] for f in W]); ss = np.concatenate([sets[nm][f][1] if pick is None else sets[nm][f][1][pick[f]] for f in W])
    return F_of(c, ss)
def F_std(nm, pick=None):
    tot = 0.0
    for f in W:
        c, ss = sets[nm][f]
        if pick is not None: c, ss = c[pick[f]], ss[pick[f]]
        tot += W[f] * F_of(c, ss)
    return tot
pt = dict(raw_common=F_raw("ortak"), raw_non=F_raw("ortak_degil"), std_common=F_std("ortak"), std_non=F_std("ortak_degil"))
bs = {k: [] for k in ("raw_c", "raw_n", "std_c", "std_n")}
for _ in range(2000):
    pc = {f: rng.integers(0, len(sets["ortak"][f][0]), len(sets["ortak"][f][0])) for f in W}
    pn = {f: rng.integers(0, len(sets["ortak_degil"][f][0]), len(sets["ortak_degil"][f][0])) for f in W}
    bs["raw_c"].append(F_raw("ortak", pc)); bs["raw_n"].append(F_raw("ortak_degil", pn)); bs["std_c"].append(F_std("ortak", pc)); bs["std_n"].append(F_std("ortak_degil", pn))
ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
diff_raw = np.array(bs["raw_n"]) - np.array(bs["raw_c"]); diff_std = np.array(bs["std_n"]) - np.array(bs["std_c"])
ratio_raw = np.array(bs["raw_n"]) / np.array(bs["raw_c"]); ratio_std = np.array(bs["std_n"]) / np.array(bs["std_c"])
out["F_difference"] = dict(point=pt, raw_diff=pt["raw_non"] - pt["raw_common"], raw_diff_ci=ci(diff_raw), std_diff=pt["std_non"] - pt["std_common"], std_diff_ci=ci(diff_std),
                           raw_ratio=pt["raw_non"] / pt["raw_common"], raw_ratio_ci=ci(ratio_raw), std_ratio=pt["std_non"] / pt["std_common"], std_ratio_ci=ci(ratio_std),
                           ci_common_raw=ci(bs["raw_c"]), ci_non_raw=ci(bs["raw_n"]), ci_common_std=ci(bs["std_c"]), ci_non_std=ci(bs["std_n"]), weights=W)
o = out["F_difference"]
print("\nF ortak degil - ortak (K^2): HAM %.1f %s | STANDARDIZE %.1f %s" % (o["raw_diff"], [round(x, 1) for x in o["raw_diff_ci"]], o["std_diff"], [round(x, 1) for x in o["std_diff_ci"]]))
print("F oran (ortak degil / ortak): HAM %.2f %s | STANDARDIZE %.2f %s" % (o["raw_ratio"], [round(x, 2) for x in o["raw_ratio_ci"]], o["std_ratio"], [round(x, 2) for x in o["std_ratio_ci"]]))
# --- dahil olma ~ log sd, aile, log n  (tekrarli gruplar)
rg["ls"] = np.log10(rg.sd + 0.1); rg["ln"] = np.log10(rg.n)
def design(df): return np.column_stack([df.ls, df.ln, (df.fam == "iron-based").astype(float), (df.fam == "other").astype(float)])
def fit(df):
    m = LogisticRegression(penalty=None, max_iter=2000).fit(design(df), df.inc.astype(int)); return m.coef_[0]
co = fit(rg); names = ["log10(sd+0.1)", "log10(n)", "iron-based (vs cuprate)", "other (vs cuprate)"]
bc = np.array([fit(rg.iloc[rng.integers(0, len(rg), len(rg))]) for _ in range(500)])
out["logit_included_on_sd"] = {nm: dict(coef=float(c), ci=ci(bc[:, i])) for i, (nm, c) in enumerate(zip(names, co))}
print("\nLojistik (tekrarli gruplar, dahil=3DSC'de, n=%d):" % len(rg))
for nm, v in out["logit_included_on_sd"].items(): print("  %-26s %7.3f  [%6.3f, %6.3f]  OR/10x=%.2f" % (nm, v["coef"], *v["ci"], np.exp(v["coef"])) if "log10(sd" in nm else "  %-26s %7.3f  [%6.3f, %6.3f]" % (nm, v["coef"], *v["ci"]))
# --- Mantel-Haenszel OR: sd>5 vs sd<=5, katmanlar aile x n-grup
rg["nb"] = pd.cut(rg.n, [1, 2, 4, 9, 10 ** 6], labels=["2", "3-4", "5-9", ">=10"])
def mh(df):
    num = den = 0.0
    for _, s in df.groupby(["fam", "nb"], observed=True):
        a = ((s.sd > 5) & s.inc).sum(); b = ((s.sd > 5) & ~s.inc).sum(); c = ((s.sd <= 5) & s.inc).sum(); d_ = ((s.sd <= 5) & ~s.inc).sum(); n = len(s)
        if n == 0: continue
        num += a * d_ / n; den += b * c / n
    return num / den if den > 0 else np.nan
mh_pt = mh(rg); mh_b = [mh(rg.iloc[rng.integers(0, len(rg), len(rg))]) for _ in range(1000)]
out["mantel_haenszel_sd_gt5"] = dict(OR=float(mh_pt), ci=ci(np.array(mh_b)[~np.isnan(mh_b)]), crude_OR=float(((rg.sd > 5) & rg.inc).sum() * ((rg.sd <= 5) & ~rg.inc).sum() / (((rg.sd > 5) & ~rg.inc).sum() * ((rg.sd <= 5) & rg.inc).sum())))
print("\nMantel-Haenszel OR (sd>5 K dahil olma, aile x boyut katmanlari): %.3f %s | ham OR %.3f" % (mh_pt, [round(x, 3) for x in out["mantel_haenszel_sd_gt5"]["ci"]], out["mantel_haenszel_sd_gt5"]["crude_OR"]))
# katman bazinda dahil olma oranlari
tab = rg.assign(cls=np.where(rg.sd > 5, "sd>5", "sd<=5")).groupby(["fam", "cls"]).inc.agg(["size", "mean"]).round(3)
out["inclusion_by_family_class"] = {"%s|%s" % k: dict(groups=int(v["size"]), rate=float(v["mean"])) for k, v in tab.iterrows()}
print(tab.to_string())
json.dump(out, open(B + "results/dsc_ek.json", "w"), indent=1, default=str)
