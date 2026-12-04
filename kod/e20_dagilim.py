"""E20 (Ek F): kosullu dagilim tahmini. M1 Gauss sabit, M2 Gauss degisen, M3 kantil LGBM, M4 MDN, M5 LGBM + artik karisimi. Tohum 50-54, bilesim-gruplu 5 kat."""
import sys, os, time, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
from scipy.stats import norm
from sklearn.model_selection import GroupKFold
TAU = np.round(np.arange(.05, .951, .05), 2); O = os.environ.get("E20_OUT", R + "e20_oof/"); EP = int(os.environ.get("E20_EP", "150")); SEEDS = [int(q) for q in os.environ.get("E20_SEEDS", "50,51,52,53,54").split(",")]; os.makedirs(O, exist_ok=True)
n_g = np.bincount(g); rep = n_g[g] > 1; sg = pd.Series(y).groupby(g).transform("std").fillna(0).to_numpy(); wide = rep & (sg > 10)


class MDN:
    """3 gizli katman x 256, K=3 Gauss, hedef standart, AdamW, 150 donem, sigma alt siniri 0.5 K (Ek F'de sabit)."""
    def __init__(s, seed): s.seed = seed

    def fit(s, X_, y_):
        import torch as t, torch.nn as nn
        t.manual_seed(s.seed); s.m, s.sd = X_.mean(0), X_.std(0) + 1e-9; s.ym, s.ys = y_.mean(), y_.std(); s.fl = .5 / s.ys
        x = t.tensor(np.clip((X_ - s.m) / s.sd, -8, 8), dtype=t.float32, device="cuda"); v = t.tensor((y_ - s.ym) / s.ys, dtype=t.float32, device="cuda")
        s.net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Dropout(.1), nn.Linear(256, 256), nn.ReLU(), nn.Dropout(.1), nn.Linear(256, 256), nn.ReLU(), nn.Dropout(.1), nn.Linear(256, 9)).to("cuda")
        opt = t.optim.AdamW(s.net.parameters(), lr=1e-3, weight_decay=1e-4); gen = t.Generator(device="cuda").manual_seed(s.seed); nb = int(np.ceil(len(v) / 512))
        for _ in range(EP):
            pi = t.randperm(len(v), device="cuda", generator=gen)
            for i in range(nb):
                j = pi[i * 512:(i + 1) * 512]; w, mu, sd = s._p(s.net(x[j]))
                lp = t.logsumexp(t.log_softmax(w, 1) - .5 * ((v[j, None] - mu) / sd) ** 2 - t.log(sd), 1)
                l = -lp.mean(); opt.zero_grad(); l.backward(); opt.step()
        s.net.eval(); return s

    def _p(s, o):
        import torch as t
        return o[:, :3], o[:, 3:6], t.nn.functional.softplus(o[:, 6:]) + s.fl

    def params(s, X_):
        import torch as t
        with t.no_grad():
            w, mu, sd = s._p(s.net(t.tensor(np.clip((X_ - s.m) / s.sd, -8, 8), dtype=t.float32, device="cuda")))
            w = t.softmax(w, 1)
        return w.cpu().numpy(), mu.cpu().numpy() * s.ys + s.ym, sd.cpu().numpy() * s.ys


def mix_q(w, mu, sd, shift=0.):
    grid = np.arange(-200, 400.01, .25); Q = np.empty((len(w), len(TAU))); NL = None
    for a in range(0, len(w), 500):
        c = (w[a:a + 500, None, :] * norm.cdf((grid[None, :, None] - mu[a:a + 500, None, :]) / sd[a:a + 500, None, :])).sum(2)
        Q[a:a + 500] = np.stack([grid[np.argmax(c >= t_, 1)] for t_ in TAU], 1)
    return Q + (shift[:, None] if np.ndim(shift) else shift)


def mix_nll(w, mu, sd, yy, shift=0.):
    z = yy - shift; return -np.log((w * norm.pdf((z[:, None] - mu) / sd) / sd).sum(1) + 1e-300)


def score(Q, yy):
    d = yy[:, None] - Q; pin = np.maximum(TAU * d, (TAU - 1) * d); return 2 * pin.mean(1)


rows = []
for sd_ in SEEDS:
    fn = O + f"s{sd_}.npz"
    if os.path.exists(fn): continue
    QS = {m: np.zeros((len(y), len(TAU))) for m in ("M1", "M2", "M3", "M4", "M5")}; NL = {m: np.zeros(len(y)) for m in ("M1", "M2", "M4", "M5")}; MU = {m: np.zeros(len(y)) for m in QS}
    t0 = time.time()
    for a, b in GroupKFold(5, shuffle=True, random_state=sd_).split(X, y, g):
        Xa, ya, ga = X[a], y[a], g[a]
        mean = lgb(seed=sd_).fit(Xa, ya); mu = mean.predict(X[b])
        oof = np.zeros(len(a))
        for p, q in GroupKFold(3, shuffle=True, random_state=sd_).split(Xa, ya, ga): oof[q] = lgb(seed=sd_).fit(Xa[p], ya[p]).predict(Xa[q])
        r = ya - oof
        s1 = np.sqrt(np.mean(r ** 2)); QS["M1"][b] = mu[:, None] + s1 * norm.ppf(TAU); NL["M1"][b] = -norm.logpdf(y[b], mu, s1); MU["M1"][b] = mu
        gm = lgb(seed=sd_, n_estimators=300).fit(Xa, np.log(r ** 2 + 1)); c = np.mean(r ** 2) / np.mean(np.exp(gm.predict(Xa)))
        s2 = np.sqrt(c * np.exp(gm.predict(X[b]))); QS["M2"][b] = mu[:, None] + s2[:, None] * norm.ppf(TAU); NL["M2"][b] = -norm.logpdf(y[b], mu, s2); MU["M2"][b] = mu
        QS["M3"][b] = np.sort(np.stack([lgb(seed=sd_, objective="quantile", alpha=float(t_)).fit(Xa, ya).predict(X[b]) for t_ in TAU], 1), 1); MU["M3"][b] = QS["M3"][b][:, 9]
        m4 = MDN(sd_).fit(Xa, ya); w, m_, s_ = m4.params(X[b]); QS["M4"][b] = mix_q(w, m_, s_); NL["M4"][b] = mix_nll(w, m_, s_, y[b]); MU["M4"][b] = (w * m_).sum(1)
        m5 = MDN(sd_).fit(Xa, r); w, m_, s_ = m5.params(X[b]); QS["M5"][b] = mix_q(w, m_, s_, mu); NL["M5"][b] = mix_nll(w, m_, s_, y[b], mu); MU["M5"][b] = mu + (w * m_).sum(1)
    np.savez_compressed(fn, **{f"Q_{k}": v.astype(np.float32) for k, v in QS.items()}, **{f"N_{k}": v for k, v in NL.items()}, **{f"MU_{k}": v for k, v in MU.items()})
    print("tohum", sd_, "%.0fs" % (time.time() - t0), flush=True)

for f in sorted(glob.glob(O + "s*.npz")):
    z = np.load(f); sd_ = int(os.path.basename(f)[1:3])
    for m in ("M1", "M2", "M3", "M4", "M5"):
        Q = z[f"Q_{m}"].astype(float); s = score(Q, y); c80 = (y >= Q[:, 1]) & (y <= Q[:, 15]); c90 = (y >= Q[:, 0]) & (y <= Q[:, 18])
        for nm, k in (("all", np.ones(len(y), bool)), ("replicated", rep), ("single", ~rep)):
            rows.append(dict(seed=sd_, method=m, rows=nm, qs19=s[k].mean(), cover80=c80[k].mean(), cover90=c90[k].mean(), width90=(Q[k, 18] - Q[k, 0]).mean(),
                             nll=z[f"N_{m}"][k].mean() if f"N_{m}" in z else np.nan, rmse=np.sqrt(np.mean((z[f"MU_{m}"][k] - y[k]) ** 2)), cover90_wide=c90[wide].mean()))
T = pd.DataFrame(rows)
if "E20_OUT" in os.environ: print(T.groupby(["rows","method"]).qs19.mean().round(3)); sys.exit()
save(T, "e20_tohum.csv")
M = T.groupby(["rows", "method"]).mean(numeric_only=True).drop(columns="seed").reset_index(); save(M, "e20_ozet.csv"); print(M.round(3).to_string())
W = T.pivot_table(index=["rows", "seed"], columns="method", values="qs19")
H = pd.DataFrame([dict(rows=r_, comp=f"M5<{o}", wins=int((W.loc[r_]["M5"] < W.loc[r_][o]).sum()), diff=float((W.loc[r_]["M5"] - W.loc[r_][o]).mean())) for r_ in ("all", "replicated", "single") for o in ("M1", "M2", "M3", "M4")])
save(H, "e20_kazanc.csv"); print(H.round(4).to_string())
