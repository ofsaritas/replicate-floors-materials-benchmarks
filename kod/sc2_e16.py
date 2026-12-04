import os
"""E16 (Ek D): SuperCon2'de bilesim tabani ve kosula gore azalma, bilesim ici permutasyon bos dagilimi (500)."""
import numpy as np, pandas as pd
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; R = B + "results/"
d = pd.read_csv(R + "sc2_temiz.csv"); n = d.groupby("comp").tc.transform("size"); r = d[n > 1].copy()


def ss(y, key):
    m = y.groupby(key).transform("mean"); return float(((y - m) ** 2).sum()), int(key.nunique() if hasattr(key, "nunique") else len(set(key)))


# formul tabani (UCI ile ayni tanimlar)
g = r.groupby("comp").tc; s2 = g.var(ddof=1); ng = g.size(); N = ng.sum()
F = float((ng * s2).sum() / N); D = float(((r.tc - g.transform("mean")) ** 2).sum() / N)
rows = [dict(condition="composition only", rows=int(N), groups=int(len(ng)), F=F, D=D, sqrtF=np.sqrt(F))]
for fam in ("cuprate", "iron-based", "other"):
    q = r[r.family == fam].groupby("comp").tc; a, b = q.var(ddof=1), q.size()
    rows.append(dict(condition=f"composition only, {fam}", rows=int(b.sum()), groups=int(len(b)), F=float((b * a).sum() / b.sum()), sqrtF=np.sqrt(float((b * a).sum() / b.sum()))))
rng = np.random.default_rng(16)
for c in ("paper", "pbin", "shape_n", "method_n", "doping_n"):
    S = r[r[c].notna()].copy(); S = S[S.groupby("comp").tc.transform("size") > 1]
    y = S.tc.reset_index(drop=True); comp = S.comp.reset_index(drop=True); lab = S[c].astype(str).reset_index(drop=True)
    s0, g0 = ss(y, comp); key = comp + "|" + lab; s1, g1 = ss(y, key); Nn = len(y)
    V0, V1 = s0 / (Nn - g0), s1 / max(Nn - g1, 1); Rr = 1 - V1 / V0
    idx = [np.where(comp.values == k)[0] for k in comp.unique()]; perm = []
    for _ in range(500):
        L = lab.values.copy()
        for ix in idx: L[ix] = rng.permutation(L[ix])
        sp, gp = ss(y, comp + "|" + pd.Series(L)); perm.append(1 - (sp / max(Nn - gp, 1)) / V0)
    perm = np.array(perm)
    rows.append(dict(condition=c, rows=Nn, groups=g0, cells=g1, V0=V0, V1=V1, R=Rr, R_null_mean=perm.mean(), R_null_q99=np.quantile(perm, .99), p=(1 + (perm >= Rr).sum()) / 501,
                     D0=s0 / Nn, D1=s1 / Nn, sqrtV0=np.sqrt(V0), sqrtV1=np.sqrt(V1)))
T = pd.DataFrame(rows); T.to_csv(R + "sc2_e16.csv", index=False); print(T.round(4).to_string())
