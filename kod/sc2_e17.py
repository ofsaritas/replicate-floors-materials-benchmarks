"""E17 (Ek D): SuperCon2'de element kesri girdisiyle LightGBM ve ExtraTrees, bilesim-gruplu 5 kat, tohum 0-4; tekrarli satirlarda D ve F payi."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from ortak05 import lgb, et, R
d = pd.read_csv(R + "sc2_temiz.csv")
fr = [dict((t[:len(t.rstrip("0123456789."))], float(t[len(t.rstrip("0123456789.")):])) for t in c.split()) for c in d.comp]
X = pd.DataFrame(fr).fillna(0).to_numpy(float); y = d.tc.to_numpy(float); g = pd.factorize(d.comp)[0]
n = np.bincount(g); rep = n[g] > 1; gm = (np.bincount(g, weights=y) / n)[g]
s2 = pd.Series(y[rep]).groupby(g[rep]).var(ddof=1); ng = pd.Series(g[rep]).value_counts().sort_index()
F = float((ng * s2).sum() / ng.sum()); D = float(((y - gm) ** 2)[rep].mean())
rows = []
for nm, mk in (("LightGBM", lgb), ("ExtraTrees", et), ("Training mean", None)):
    for sd in range(5):
        p = np.zeros(len(y))
        for a, b in GroupKFold(5, shuffle=True, random_state=sd).split(X, y, g):
            p[b] = y[a].mean() if mk is None else mk(seed=sd).fit(X[a], y[a]).predict(X[b])
        e = (p - y) ** 2
        rows.append(dict(model=nm, seed=sd, rmse=np.sqrt(e.mean()), rmse_rep=np.sqrt(e[rep].mean()), rmse_single=np.sqrt(e[~rep].mean()), mse_rep=e[rep].mean(), D=D, F=F, share_D=D / e[rep].mean(), share_F=F / e[rep].mean()))
T = pd.DataFrame(rows); T.to_csv(R + "sc2_e17_tohum.csv", index=False)
M = T.groupby("model").mean(numeric_only=True).drop(columns="seed").reset_index(); M["rmse_sd"] = T.groupby("model").rmse.std().values
M["rows"], M["rep_rows"], M["features"] = len(y), int(rep.sum()), X.shape[1]
M.to_csv(R + "sc2_e17.csv", index=False); print(M.round(4).to_string())
