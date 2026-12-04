"""E23 (Ek I): floor_audit ham deneysel bant araligi verisinde (Zhuo 2018). Matbench surumunun tekrar sayimi da kaydedilir."""
import sys, os, gzip, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from pymatgen.core import Composition
from floor_audit import floor_audit
from ortak05 import lgb, et, R, B


def frac(f):
    try:
        c = Composition(f).fractional_composition
        return {str(e): round(a, 3) for e, a in c.items()}
    except Exception:
        return None


key = lambda fr: " ".join("%s%g" % (e, fr[e]) for e in sorted(fr))
# Matbench: yalnizca sayim
j = json.load(gzip.open(B + "dataset/matbench_expt_gap/matbench_expt_gap.json.gz"))
mb = pd.DataFrame(j["data"], columns=j["columns"]); kb = pd.Series([key(frac(f)) for f in mb.composition])
nb = kb.map(kb.value_counts())
# ham veri
j = json.load(gzip.open(B + "dataset/expt_gap_zhuo/expt_gap.json.gz")); d = pd.DataFrame(j["data"], columns=j["columns"])
fr = [frac(f) for f in d.formula]; ok = np.array([x is not None for x in fr]); d = d[ok].reset_index(drop=True); fr = [x for x in fr if x is not None]
d["comp"] = [key(x) for x in fr]
X = pd.DataFrame(fr).fillna(0).to_numpy(float); y = d["gap expt"].to_numpy(float); g = pd.factorize(d.comp)[0]
n = np.bincount(g); rep = n[g] > 1
cnt = dict(matbench_rows=len(mb), matbench_rep_groups=int((kb.value_counts() > 1).sum()), matbench_rep_rows=int((nb > 1).sum()),
           raw_rows=int(ok.size), parsed_rows=len(d), unparsed=int((~ok).sum()), compositions=len(n), rep_groups=int((n > 1).sum()), rep_rows=int(rep.sum()),
           zero_gap_share=float((y == 0).mean()), features=X.shape[1])
pd.Series(cnt).to_csv(R + "e23_sayim.csv", header=["value"]); print(cnt)
O = R + "e23_oof/"; os.makedirs(O, exist_ok=True)
P = {}
for nm, mk in (("LightGBM", lgb), ("ExtraTrees", et), ("Training mean", None)):
    P[nm] = []
    for sd in range(5):
        f = O + f"{nm.replace(' ', '_')}_{sd}.npy"
        if os.path.exists(f): P[nm].append(np.load(f)); continue
        p = np.zeros(len(y))
        for a, b in GroupKFold(5, shuffle=True, random_state=sd).split(X, y, g):
            p[b] = y[a].mean() if mk is None else mk(seed=sd).fit(X[a], y[a]).predict(X[b])
        np.save(f, p); P[nm].append(p)
T = floor_audit(y, g, P, reference="Training mean"); T.insert(0, "data", "Band gap")
T.to_csv(R + "e23_skor.csv", index=False)
print(T[["learner", "rmse_all", "rmse_rep", "rmse_single", "rmse_ceiling", "share_D", "share_F", "E", "E_lo", "E_hi", "S", "S_D", "S_D_lo", "S_D_hi", "S_F"]].round(4).to_string())
