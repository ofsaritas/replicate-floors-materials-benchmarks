"""E8: esli grup-bootstrap, Holm, Nadeau-Bengio; ayristirma MSE_rep = D + kalan; alt kume siralamalari; pay CI (D ve F)."""
import sys, itertools, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
from scipy.stats import t as tdist
ML = [m for m in ("LightGBM", "XGBoost", "CatBoost", "RandomForest", "ExtraTrees", "MLP", "Ridge") if os.path.exists(R + f"final05_oof/{m}_group_4.npz")]
P = {m: [np.load(R + f"final05_oof/{m}_group_{s}.npz")["p"] for s in range(5)] for m in ML}
E = {m: np.mean([(p - y) ** 2 for p in P[m]], 0) for m in ML}
G = len(n); sumg = lambda v: np.bincount(g, v, minlength=G)
cls = {"all rows": np.ones(len(y), bool), "replicated": rep, "single": ~rep}
rows = []
for nm, k in cls.items():
    for m in ML: rows.append(dict(subset=nm, model=m, rmse=float(np.sqrt(E[m][k].mean()))))
T = pd.DataFrame(rows); T["rank"] = T.groupby("subset").rmse.rank(); save(T, "e8_siralama.csv"); print(T.pivot(index="model", columns="subset", values="rmse").round(3))
# ayristirma (grup duzeyi; tahmin grup icinde sabit mi?)
rows = []
for m in ML:
    z = [];
    for p in P[m]:
        pb = sumg(p) / n; wit = np.abs(p - pb[g])[rep].max(); e2 = ((p - y) ** 2)[rep].mean(); btw = ((p - gm[g]) ** 2)[rep].mean(); z.append((e2, btw, wit))
    z = np.array(z); rows.append(dict(model=m, mse_rep=z[:, 0].mean(), D=D, F=F, between=z[:, 1].mean(), check=(z[:, 0] - D - z[:, 1]).mean(), max_within_pred_spread=z[:, 2].max(), share_D=D / z[:, 0].mean(), share_F=F / z[:, 0].mean(), excess_over_F=z[:, 0].mean() - F))
A_ = pd.DataFrame(rows); rng = np.random.default_rng(0); U = np.where(n > 1)[0]; wF = np.nan_to_num(s2) * n
BS = [rng.choice(U, len(U)) for _ in range(2000)]
for m in ML:
    gE = sumg(np.where(rep, E[m], 0)); fs = [(wF[b].sum() / gE[b].sum(), SS[b].sum() / gE[b].sum(), (gE[b].sum() - wF[b].sum()) / n[b].sum()) for b in BS]; q = np.quantile(fs, [.025, .975], axis=0)
    A_.loc[A_.model == m, ["share_F_lo", "share_F_hi", "share_D_lo", "share_D_hi", "exc_lo", "exc_hi"]] = [q[0, 0], q[1, 0], q[0, 1], q[1, 1], q[0, 2], q[1, 2]]
save(A_, "e8_ayristirma.csv"); print(A_.round(3).to_string())
# esli grup bootstrap
rows = []; rng = np.random.default_rng(1)
for nm, k in cls.items():
    ng = sumg(k.astype(float)); U_ = np.where(ng > 0)[0]; gE = {m: sumg(np.where(k, E[m], 0)) for m in ML}; bs = {m: [] for m in ML}
    for _ in range(4000):
        b = rng.choice(U_, len(U_)); den = ng[b].sum()
        for m in ML: bs[m].append(np.sqrt(gE[m][b].sum() / den))
    for a, b in itertools.combinations(ML, 2):
        dd = np.array(bs[a]) - np.array(bs[b]); est = np.sqrt(E[a][k].mean()) - np.sqrt(E[b][k].mean()); lo, hi = np.quantile(dd, [.025, .975]); pv = min(1, 2 * min((1 + (dd >= 0).sum()) / (len(dd) + 1), (1 + (dd <= 0).sum()) / (len(dd) + 1)))
        fd = []
        for s in range(5):
            for tr, te in gsplit(s):
                te = te[k[te]]; fd.append(rmse(P[a][s][te], y[te]) - rmse(P[b][s][te], y[te]))
        fd = np.array(fd); tv = fd.mean() / np.sqrt((1 / 25 + 1 / 4) * fd.var(ddof=1)); pn = 2 * tdist.sf(abs(tv), 24)
        rows.append(dict(subset=nm, a=a, b=b, diff=est, lo=lo, hi=hi, se=dd.std(), p_boot=pv, p_nb=pn))
B_ = pd.DataFrame(rows)
for c in ("p_boot", "p_nb"):
    for nm in cls:
        i = B_.index[B_.subset == nm]; p = B_.loc[i, c].to_numpy(); o = np.argsort(p); h = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]); ph = np.empty(len(p)); ph[o] = np.minimum(h, 1); B_.loc[i, c + "_holm"] = ph
save(B_, "e8_esli.csv"); print(B_.round(4).to_string())
