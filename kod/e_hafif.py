"""E2, E5, E6, E7, E10, E11 (CPU + GPU-MLP). Kullanim: e_hafif.py e2 e5 ... ; parca bitince csv yazilir."""
import sys, time, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def rowstat(p, yy, idx):
    """Tam OOF tahmininden ozet (idx: kullanilan satirlar)."""
    e2 = (p - yy) ** 2; r = rep[idx]
    return dict(rmse=float(np.sqrt(e2.mean())), mae=float(np.abs(p - yy).mean()), mse_rep=float(e2[r].mean()), rmse_single=float(np.sqrt(e2[~r].mean())))


def e2():
    rows = []; REP = {"81 descriptors": X, "element fractions": N, "both": np.hstack([X, N])}
    ML = {"LightGBM": lgb, "ExtraTrees": et, "MLP": MODELS["MLP"], "Ridge": lambda seed=0: make_pipeline(StandardScaler(), Ridge(1.0)), "kNN": lambda seed=0: make_pipeline(StandardScaler(), KNeighborsRegressor(5, weights="distance")),
          "mean": None}
    for sd in range(3):
        sp = gsplit(sd)
        for rn, Z in REP.items():
            for m, mk in ML.items():
                if m == "mean" and rn != "81 descriptors": continue
                o = np.zeros(len(y))
                for a, b in sp: o[b] = y[a].mean() if mk is None else mk(seed=sd).fit(Z[a], y[a]).predict(Z[b])
                rows.append(dict(rep=rn, model=m, seed=sd, **rowstat(o, y, np.arange(len(y))))); print(rows[-1], flush=True)
        save(rows, "e2_temsil.csv")


def curate(rule, Xa, ya, ga):
    """Egitim (veya test) gruplarini kurala gore isle: (X, hedef, satir/grup secimi)."""
    if rule == "rows": return Xa, ya
    x, m, c, v, u, inv = agg(Xa, ya, ga); sd = np.where(c > 1, np.sqrt(np.nan_to_num(v)), 0.)
    med = pd.Series(ya).groupby(inv).median().to_numpy()
    if rule == "mean": return x, m
    if rule == "median": return x, med
    k = keep(rule, m, sd); return x[k], m[k]


def keep(rule, m, sd):
    if rule in ("rows", "mean", "median"): return np.ones(len(m), bool)
    if rule == "sd5": return sd <= 5
    if rule == "sd5/2": return np.where(m > 10, sd <= 5, sd <= 2)
    if rule == "rsd20": return sd <= .2 * m
    raise ValueError(rule)


RULES = ["rows", "mean", "median", "sd5", "sd5/2", "rsd20"]


def e5():
    rows = []
    for sd in range(5):
        for f, (a, b) in enumerate(gsplit(sd)):
            xt, mt, ct, vt, ut, it = agg(X[b], y[b], g[b]); sdt = np.where(ct > 1, np.sqrt(np.nan_to_num(vt)), 0.)
            for m, mk in (("LightGBM", lgb), ("XGBoost", lambda seed: xgb(seed)), ("ExtraTrees", et)):
                for tr in RULES:
                    Xa, ya = curate(tr, X[a], y[a], g[a]); p = mk(seed=sd).fit(Xa, ya).predict(xt); pr = p[it]
                    for ev in ["rows", "mean", "sd5", "sd5/2", "rsd20"]:
                        k = keep(ev, mt, sdt)
                        if ev == "rows": t, q, w = y[b], pr, None
                        else: t, q = mt[k], p[k]
                        rows.append(dict(seed=sd, fold=f, model=m, train=tr, eval=ev, sse=float(((q - t) ** 2).sum()), sae=float(np.abs(q - t).sum()), m=len(t), ntr=len(ya)))
            print("e5", sd, f, flush=True)
        save(rows, "e5_kurasyon.csv")


def vmodel(Xg, c, v, sd):
    k = c > 1; return lgb(sd, n_estimators=200, num_leaves=15).fit(Xg[k], np.log(v[k] + .01), sample_weight=np.minimum(c[k] - 1, 10))


def rcn(Xg, m, c, v, sd, vhat=None):
    if vhat is None:
        vhat = np.exp(vmodel(Xg, c, v, sd).predict(Xg)); vhat *= np.nanmean(v) / np.mean(vhat[c > 1])
    oof = np.zeros(len(m))
    for p, q in KFold(3, shuffle=True, random_state=sd).split(Xg): oof[q] = lgb(sd).fit(Xg[p], m[p]).predict(Xg[q])
    tau2 = max(np.mean((m - oof) ** 2 - vhat / c), 1.); w = 1 / (tau2 + vhat / c); return lgb(sd).fit(Xg, m, sample_weight=w / w.mean())


def e6():
    rows = []
    for sd in range(40, 45):
        for f, (a, b) in enumerate(gsplit(sd)):
            xt, mt, ct, vt, ut, it = agg(X[b], y[b], g[b]); hi = mt >= 77
            x0, m0, c0, v0, u0, i0 = agg(X[a], y[a], g[a]); vh = np.exp(vmodel(x0, c0, v0, sd).predict(x0)); vh *= np.nanmean(v0) / np.mean(vh[c0 > 1])
            rng = np.random.default_rng(sd * 10 + f); z = rng.standard_normal(len(a))
            for kap in (0., .5, 1., 2.):
                ya = y[a] + kap * np.sqrt(vh[i0]) * z; xg, m, c, v, u, i = agg(X[a], ya, g[a])
                P = {"MSE rows": lgb(sd).fit(X[a], ya), "MSE group": lgb(sd).fit(xg, m), "MAE": lgb(sd, objective="l1").fit(X[a], ya), "Huber5": lgb(sd, objective="huber", alpha=5.).fit(X[a], ya),
                     "RCN estimated": rcn(xg, m, c, v, sd), "RCN oracle": rcn(xg, m, c, v, sd, vhat=(1 + kap ** 2) * vh)}
                for nm, mo in P.items():
                    e = mo.predict(xt) - mt; rows.append(dict(seed=sd, fold=f, kappa=kap, model=nm, sse=float((e ** 2).sum()), sae=float(np.abs(e).sum()), m=len(e), sse_hi=float((e[hi] ** 2).sum()), m_hi=int(hi.sum())))
            print("e6", sd, f, flush=True)
        save(rows, "e6_gurultu.csv")


def e7():
    rows = []
    for sd in range(3):
        sp = gsplit(sd)
        for fr in (.1, .2, .4, .6, .8, 1.):
            for m in ("LightGBM", "ExtraTrees", "MLP"):
                o = np.zeros(len(y)); nt = []
                for f, (a, b) in enumerate(sp):
                    u = np.unique(g[a]); u = np.random.default_rng(sd * 100 + f).permutation(u)[:int(fr * len(u))]; k = a[np.isin(g[a], u)]; nt.append(len(k)); o[b] = MODELS[m](seed=sd).fit(X[k], y[k]).predict(X[b])
                rows.append(dict(model=m, seed=sd, frac=fr, ntrain=np.mean(nt), **rowstat(o, y, np.arange(len(y))))); print(rows[-1], flush=True)
        save(rows, "e7_egri.csv")


def e10():
    rows = []
    for sd in range(30, 40):
        for f, (a, b) in enumerate(gsplit(sd)):
            u = np.random.default_rng(sd * 10 + f).permutation(np.unique(g[a])); cal = np.isin(g[a], u[:int(.25 * len(u))]); tr, ca = a[~cal], a[cal]
            mo = lgb(sd).fit(X[tr], y[tr]); pc, pb = mo.predict(X[ca]), mo.predict(X[b])
            oof = np.zeros(len(tr))
            for p, q in GroupKFold(3, shuffle=True, random_state=sd).split(tr, groups=g[tr]): oof[q] = lgb(sd).fit(X[tr][p], y[tr][p]).predict(X[tr][q])
            rm = lgb(sd, n_estimators=200, num_leaves=15).fit(X[tr], np.log(np.abs(y[tr] - oof) + .1)); sc, sb = np.exp(rm.predict(X[ca])), np.exp(rm.predict(X[b]))
            xg, m, c, v, _, _ = agg(X[tr], y[tr], g[tr]); vm = vmodel(xg, c, v, sd); k = np.nanmean(v) / np.mean(np.exp(vm.predict(xg[c > 1]))); tau2 = max(np.mean((y[tr] - oof) ** 2) - np.mean(np.exp(vm.predict(X[tr])) * k), 1.)
            rc, rb = np.sqrt(tau2 + k * np.exp(vm.predict(X[ca]))), np.sqrt(tau2 + k * np.exp(vm.predict(X[b]))); rng = np.random.default_rng(sd)
            for al in (.2, .1, .05):
                qf = lambda s: np.sort(s)[min(int(np.ceil((len(s) + 1) * (1 - al))) - 1, len(s) - 1)]
                I = {}
                for nm, (uc, ub) in {"constant": (np.ones(len(ca)), np.ones(len(b))), "residual": (sc, sb), "replicate": (rc, rb), "shuffled": (rng.permutation(rc), rng.permutation(rb))}.items():
                    h = qf(np.abs(y[ca] - pc) / uc); I[nm] = (pb - h * ub, pb + h * ub)
                ql, qh = lgb(sd, objective="quantile", alpha=al / 2).fit(X[tr], y[tr]), lgb(sd, objective="quantile", alpha=1 - al / 2).fit(X[tr], y[tr])
                h = qf(np.maximum(ql.predict(X[ca]) - y[ca], y[ca] - qh.predict(X[ca]))); I["CQR"] = (ql.predict(X[b]) - h, qh.predict(X[b]) + h)
                for nm, (lo, hi) in I.items():
                    cv = (y[b] >= lo) & (y[b] <= hi); iw = (hi - lo) + 2 / al * (np.maximum(lo - y[b], 0) + np.maximum(y[b] - hi, 0)); fb = fam[b]
                    rows.append(dict(seed=sd, fold=f, alpha=al, method=nm, cover=cv.mean(), width=(hi - lo).mean(), iscore=iw.mean(), c_rep=cv[rep[b]].mean(), c_single=cv[~rep[b]].mean(), **{"c_" + q: cv[fb == q].mean() for q in ("cuprate", "iron-based", "other")}))
            print("e10", sd, f, flush=True)
        save(rows, "e10_aralik.csv")


def e11():
    rows = []
    for q in ("cuprate", "iron-based", "other"):
        a, b = np.where(fam != q)[0], np.where(fam == q)[0]; a = a[~np.isin(g[a], g[b])]
        Fq = stats(g[b][rep[b]], y[b][rep[b]])["F"]
        for sd in range(3):
            for m in ("LightGBM", "ExtraTrees", "MLP"):
                p = MODELS[m](seed=sd).fit(X[a], y[a]).predict(X[b]); r = rep[b]; e2_ = (p - y[b]) ** 2
                rows.append(dict(family=q, model=m, seed=sd, rmse=rmse(p, y[b]), rmse_mean=rmse(np.full(len(b), y[a].mean()), y[b]), F=Fq, mse_rep=e2_[r].mean(), share=Fq / e2_[r].mean(), n=len(b)))
            print("e11", q, sd, flush=True)
        save(rows, "e11_aile.csv")


for k in sys.argv[1:]: t0 = time.time(); globals()[k](); print(k, "BITTI %.0fs" % (time.time() - t0), flush=True)
