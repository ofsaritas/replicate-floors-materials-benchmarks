"""E18 (UCI ile ortak bilesimlerde yayilim karsilastirmasi) ve E19 (aykiri deger duyarliligi), Ek E."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from ortak05 import lgb, et, R, um, EL, y as yu
s = pd.read_csv(R + "sc2_temiz.csv")

# UCI anahtari: SuperCon2 ile ayni bicim (alfabetik element, 3 ondalik kesir)
A = um[EL].to_numpy(float); A = A / A.sum(1, keepdims=True)
u = pd.DataFrame(dict(comp=[" ".join(f"{e}{a:.3f}" for e, a in sorted(zip(EL, r)) if a > 0) for r in A], tc=yu))


def pooled(t):
    g = t.groupby("comp").tc; return float(((t.tc - g.transform("mean")) ** 2).sum()), len(t), t.comp.nunique()


# E18
nu, ns = u.comp.value_counts(), s.comp.value_counts()
common = sorted(set(nu[nu > 1].index) & set(ns[ns > 1].index))
U, S = u[u.comp.isin(common)], s[s.comp.isin(common)]
su, nU, gU = pooled(U); ss_, nS, gS = pooled(S); Vu, Vs = su / (nU - gU), ss_ / (nS - gS)
cu = {c: (lambda q: (float(((q - q.mean()) ** 2).sum()), len(q)))(U.tc[U.comp == c]) for c in common}
cs = {c: (lambda q: (float(((q - q.mean()) ** 2).sum()), len(q)))(S.tc[S.comp == c]) for c in common}
rng = np.random.default_rng(18); bs = []
for _ in range(2000):
    b = rng.choice(len(common), len(common)); k = [common[i] for i in b]
    a1, n1 = sum(cu[c][0] for c in k), sum(cu[c][1] for c in k); a2, n2 = sum(cs[c][0] for c in k), sum(cs[c][1] for c in k)
    bs.append(a2 / (n2 - len(k)) - a1 / (n1 - len(k)))
lo, hi = np.quantile(bs, [.025, .975])
rg = U.groupby("comp").tc.agg(["min", "max"]); j = S.join(rg, on="comp"); inside = float(((j.tc >= j["min"] - 5) & (j.tc <= j["max"] + 5)).mean())
E18 = pd.DataFrame([dict(common_compositions=len(common), uci_rows=nU, sc2_rows=nS, V_uci=Vu, V_sc2=Vs, sqrtV_uci=np.sqrt(Vu), sqrtV_sc2=np.sqrt(Vs), diff=Vs - Vu, diff_lo=lo, diff_hi=hi, ratio=Vs / Vu, share_sc2_within_uci_range_5K=inside)])
E18.to_csv(R + "sc2_e18.csv", index=False); print(E18.round(4).T.to_string())

# E19
n = s.groupby("comp").tc.transform("size"); med = s.groupby("comp").tc.transform("median")
mad = s.groupby("comp").tc.transform(lambda q: (q - q.median()).abs().median())
out = (n > 1) & ((s.tc - med).abs() > 5 * np.maximum(1.4826 * mad, 1.0))
t = s[~out].copy(); print("cikan", int(out.sum()), "/", int((n > 1).sum()))
n2 = t.groupby("comp").tc.transform("size"); r = t[n2 > 1]; g = r.groupby("comp").tc
F = float((g.size() * g.var(ddof=1)).sum() / g.size().sum()); D = float(((r.tc - g.transform("mean")) ** 2).sum() / len(r))
rows = [dict(item="removed rows", value=int(out.sum())), dict(item="replicated rows before", value=int((n > 1).sum())), dict(item="removed share", value=float(out.sum() / (n > 1).sum())),
        dict(item="F", value=F), dict(item="sqrtF", value=np.sqrt(F)), dict(item="D", value=D)]
rng = np.random.default_rng(19)
for c in ("pbin", "shape_n"):
    S2 = r[r[c].notna()]; S2 = S2[S2.groupby("comp").tc.transform("size") > 1]
    yy, cc, ll = S2.tc.reset_index(drop=True), S2.comp.reset_index(drop=True), S2[c].astype(str).reset_index(drop=True)
    def V(key): m = yy.groupby(key).transform("mean"); return float(((yy - m) ** 2).sum()) / (len(yy) - key.nunique())
    V0 = V(cc); Rr = 1 - V(cc + "|" + ll) / V0; idx = [np.where(cc.values == k)[0] for k in cc.unique()]; pr = []
    for _ in range(500):
        L = ll.values.copy()
        for ix in idx: L[ix] = rng.permutation(L[ix])
        pr.append(1 - V(cc + "|" + pd.Series(L)) / V0)
    pr = np.array(pr); rows += [dict(item=f"{c} rows", value=len(yy)), dict(item=f"{c} R", value=Rr), dict(item=f"{c} null q99", value=np.quantile(pr, .99)), dict(item=f"{c} p", value=(1 + (pr >= Rr).sum()) / 501)]
fr = [dict((q[:len(q.rstrip("0123456789."))], float(q[len(q.rstrip("0123456789.")):])) for q in c.split()) for c in t.comp]
X = pd.DataFrame(fr).fillna(0).to_numpy(float); y = t.tc.to_numpy(float); gg = pd.factorize(t.comp)[0]; nn = np.bincount(gg); rep = nn[gg] > 1
for nm, mk in (("LightGBM", lgb), ("ExtraTrees", et)):
    sh, shD, rm = [], [], []
    for sd in range(5):
        p = np.zeros(len(y))
        for a, b in GroupKFold(5, shuffle=True, random_state=sd).split(X, y, gg): p[b] = mk(seed=sd).fit(X[a], y[a]).predict(X[b])
        e = (p - y) ** 2; sh.append(F / e[rep].mean()); shD.append(D / e[rep].mean()); rm.append(np.sqrt(e.mean()))
    rows += [dict(item=f"{nm} rmse", value=np.mean(rm)), dict(item=f"{nm} share_F", value=np.mean(sh)), dict(item=f"{nm} share_D", value=np.mean(shD))]
E19 = pd.DataFrame(rows); E19.to_csv(R + "sc2_e19.csv", index=False); print(E19.round(4).to_string())
