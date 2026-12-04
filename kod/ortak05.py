"""Ortak yukleme, gruplama, taban ve ogreniciler (Ek C deneyleri)."""
import numpy as np, pandas as pd, os
from sklearn.model_selection import GroupKFold, KFold
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
S, R = B + "dataset/superconductivity_464/", B + "results/"
NT = int(os.environ.get("NT", "8"))
d = pd.read_csv(S + "train.csv"); um = pd.read_csv(S + "unique_m.csv")
X = d.iloc[:, :-1].to_numpy(float); y = d.critical_temp.to_numpy(float)
g = pd.factorize(pd.Series([tuple(r) for r in np.round(X, 4)]))[0]
EL = [c for c in um.columns if c not in ("critical_temp", "material")]
A = um[EL].to_numpy(float); N = A / A.sum(1, keepdims=True)
n = np.bincount(g); gm = np.bincount(g, y) / n; SS = np.bincount(g, (y - gm[g]) ** 2)
s2 = np.where(n > 1, SS / np.maximum(n - 1, 1), np.nan); rep = n[g] > 1
_o = um.O > 0
fam = np.where((um.Cu > 0) & _o, "cuprate", np.where((um.Fe > 0) & ((um.As > 0) | (um.Se > 0) | (um.P > 0) | (um.Te > 0) | (um.S > 0)), "iron-based", "other"))


def stats(gg, yy):
    """F, D, havuz varyansi ve medyan sd; gg keyfi etiket."""
    k = pd.factorize(gg)[0]; c = np.bincount(k); m = np.bincount(k, yy) / c; ss = np.bincount(k, (yy - m[k]) ** 2); r = c > 1
    v = ss[r] / (c[r] - 1)
    return dict(rows=int(c[r].sum()), groups=int(r.sum()), F=(c[r] * v).sum() / c[r].sum(), D=ss[r].sum() / c[r].sum(),
                pooled=ss[r].sum() / (c[r] - 1).sum(), med_sd=float(np.median(np.sqrt(v))))


F = stats(g[rep], y[rep])["F"]; D = stats(g[rep], y[rep])["D"]


def gsplit(seed, k=5):
    return list(GroupKFold(k, shuffle=True, random_state=seed).split(X, y, np.random.default_rng(seed).permutation(g.max() + 1)[g]))


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def lgb(seed=0, nt=None, **k):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(**{**dict(n_estimators=600, learning_rate=.05, num_leaves=63, min_child_samples=10, subsample=.8, subsample_freq=1,
                                   colsample_bytree=.5, n_jobs=nt or NT, verbose=-1), **k}, random_state=seed)


def xgb(seed=0, dev="cpu", **k):
    from xgboost import XGBRegressor
    return XGBRegressor(**{**dict(n_estimators=600, learning_rate=.05, max_depth=8, subsample=.8, colsample_bytree=.5, tree_method="hist", n_jobs=NT, device=dev), **k}, random_state=seed)


def cat(seed=0, **k):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(**{**dict(iterations=1500, learning_rate=.05, depth=8, thread_count=NT, verbose=0, allow_writing_files=False), **k}, random_seed=seed)


def rf(seed=0, **k):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(**{**dict(n_estimators=400, max_features=.33, n_jobs=NT), **k}, random_state=seed)


def et(seed=0, **k):
    from sklearn.ensemble import ExtraTreesRegressor
    return ExtraTreesRegressor(**{**dict(n_estimators=400, max_features=.33, n_jobs=NT), **k}, random_state=seed)


class MLP:
    """Artik bloklu MLP, GPU; standartlastirma yalniz egitimden, sabit epoch + one-cycle (erken durdurma yok)."""
    def __init__(s, seed=0, width=512, blocks=3, drop=.1, lr=1e-3, wd=1e-4, epochs=80, bs=512, **k):
        s.__dict__.update(seed=seed, width=width, blocks=blocks, drop=drop, lr=lr, wd=wd, epochs=epochs, bs=bs)

    def _x(s, X_):
        import torch as t
        return t.tensor(np.clip((X_ - s.m) / s.sd, -8, 8), dtype=t.float32, device="cuda")

    def fit(s, X_, y_, sample_weight=None):
        import torch as t, torch.nn as nn
        t.manual_seed(s.seed)
        s.m, s.sd = X_.mean(0), X_.std(0) + 1e-9; s.ym, s.ys = y_.mean(), y_.std()
        x = s._x(X_); v = t.tensor((y_ - s.ym) / s.ys, dtype=t.float32, device="cuda")
        w = t.ones(len(v), device="cuda") if sample_weight is None else t.tensor(sample_weight, dtype=t.float32, device="cuda")

        class Bl(nn.Module):
            def __init__(b, q, p):
                super().__init__(); b.f = nn.Sequential(nn.LayerNorm(q), nn.Linear(q, q), nn.GELU(), nn.Dropout(p), nn.Linear(q, q))

            def forward(b, z): return z + b.f(z)
        net = nn.Sequential(nn.Linear(x.shape[1], s.width), *[Bl(s.width, s.drop) for _ in range(s.blocks)], nn.LayerNorm(s.width), nn.Linear(s.width, 1)).to("cuda")
        opt = t.optim.AdamW(net.parameters(), lr=s.lr, weight_decay=s.wd); nb = int(np.ceil(len(v) / s.bs))
        sch = t.optim.lr_scheduler.OneCycleLR(opt, max_lr=s.lr, total_steps=nb * s.epochs)
        gen = t.Generator(device="cuda").manual_seed(s.seed)
        for _ in range(s.epochs):
            pi = t.randperm(len(v), device="cuda", generator=gen)
            for i in range(nb):
                j = pi[i * s.bs:(i + 1) * s.bs]; l = (w[j] * (net(x[j]).squeeze(1) - v[j]) ** 2).mean()
                opt.zero_grad(); l.backward(); opt.step(); sch.step()
        s.net = net.eval(); return s

    def predict(s, X_):
        import torch as t
        with t.no_grad():
            return s.net(s._x(X_)).squeeze(1).cpu().numpy().astype(float) * s.ys + s.ym


MODELS = {"LightGBM": lgb, "XGBoost": xgb, "CatBoost": cat, "RandomForest": rf, "ExtraTrees": et, "MLP": lambda seed=0, **k: MLP(seed=seed, **k)}


def agg(Xa, ya, ga):
    u, ix, inv, c = np.unique(ga, return_index=True, return_inverse=True, return_counts=True)
    m = np.bincount(inv, ya) / c; ss = np.bincount(inv, (ya - m[inv]) ** 2)
    return Xa[ix], m, c, np.where(c > 1, ss / np.maximum(c - 1, 1), np.nan), u, inv


def save(rows, name):
    pd.DataFrame(rows).to_csv(R + name + ".tmp", index=False); os.replace(R + name + ".tmp", R + name)
