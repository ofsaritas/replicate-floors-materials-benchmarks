"""E22 (Ek H): floor_audit ile tabana gore duzeltilmis beceri. UCI 464 (final05_oof) ve SuperCon2 (E17 yeniden, OOF kaydedilir)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from floor_audit import floor_audit

# 1 UCI 464
from ortak05 import y, g, gsplit, R, D as D_e8, lgb, et
ML = ("LightGBM", "XGBoost", "CatBoost", "RandomForest", "ExtraTrees", "MLP", "Ridge")
P = {m: [np.load(R + f"final05_oof/{m}_group_{s}.npz")["p"] for s in range(5)] for m in ML}
P["Training mean"] = []
for s in range(5):
    p = np.zeros(len(y))
    for a, b in gsplit(s): p[b] = y[a].mean()
    P["Training mean"].append(p)
U = floor_audit(y, g, P, reference="Training mean"); U.insert(0, "data", "UCI 464")
assert abs(U.D.iloc[0] - D_e8) < 1e-9, "D E8 ile ayni degil"
e8 = pd.read_csv(R + "e8_ayristirma.csv").set_index("model")
for m in ML[:-1]:
    assert abs(U.set_index("learner").share_D[m] - e8.share_D[m]) < 1e-9, m
print("UCI E8 tutarliligi: tamam")

# 2 SuperCon2, E17 ile ayni ayarlar
d = pd.read_csv(R + "sc2_temiz.csv")
fr = [dict((t[:len(t.rstrip("0123456789."))], float(t[len(t.rstrip("0123456789.")):])) for t in c.split()) for c in d.comp]
X2 = pd.DataFrame(fr).fillna(0).to_numpy(float); y2 = d.tc.to_numpy(float); g2 = pd.factorize(d.comp)[0]
O = R + "e22_sc2_oof/"; os.makedirs(O, exist_ok=True)
P2 = {}
for nm, mk in (("LightGBM", lgb), ("ExtraTrees", et), ("Training mean", None)):
    P2[nm] = []
    for sd in range(5):
        f = O + f"{nm.replace(' ', '_')}_{sd}.npy"
        if os.path.exists(f): P2[nm].append(np.load(f)); continue
        p = np.zeros(len(y2))
        for a, b in GroupKFold(5, shuffle=True, random_state=sd).split(X2, y2, g2):
            p[b] = y2[a].mean() if mk is None else mk(seed=sd).fit(X2[a], y2[a]).predict(X2[b])
        np.save(f, p); P2[nm].append(p)
t17 = pd.read_csv(R + "sc2_e17_tohum.csv")
chk = []
for nm in P2:
    for sd in range(5):
        old = t17[(t17.model == nm) & (t17.seed == sd)].rmse.iloc[0]; new = np.sqrt(((P2[nm][sd] - y2) ** 2).mean())
        chk.append(dict(model=nm, seed=sd, rmse_e17=old, rmse_e22=new, diff=new - old))
C = pd.DataFrame(chk); C.to_csv(R + "e22_sc2_kontrol.csv", index=False); print("SC2 E17 tekrar, en buyuk fark (K): %.4f" % C["diff"].abs().max())
S2 = floor_audit(y2, g2, P2, reference="Training mean"); S2.insert(0, "data", "SuperCon2")
T = pd.concat([U, S2], ignore_index=True)
T.to_csv(R + "e22_skor.csv", index=False)
print(T[["data", "learner", "rmse_rep", "rmse_ceiling", "E", "E_lo", "E_hi", "S", "S_D", "S_D_lo", "S_D_hi", "S_F"]].round(4).to_string())
