"""final05 tasarimina MLP ve Ridge ekler: 5 tohum x 5 kat, random ve grup; OOF ayni klasore yazilir."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
out = R + "final05_oof/"
for s in range(5):
    for sn, sp in (("random", list(KFold(5, shuffle=True, random_state=s).split(X))), ("group", gsplit(s))):
        for m, mk in (("MLP", MODELS["MLP"]), ("Ridge", lambda seed=0: make_pipeline(StandardScaler(), Ridge(1.0)))):
            f = f"{out}{m}_{sn}_{s}.npz"
            if os.path.exists(f): continue
            o = np.zeros(len(y)); seen = np.zeros(len(y), bool)
            for a, b in sp: o[b] = mk(seed=s).fit(X[a], y[a]).predict(X[b]); seen[b] = np.isin(g[b], g[a])
            np.savez(f + ".tmp.npz", p=o, seen=seen); os.replace(f + ".tmp.npz", f); print(m, sn, s, "%.3f" % rmse(o, y), flush=True)
