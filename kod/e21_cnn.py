"""E21 (Ek G): periyodik tablo goruntusu + CNN; ERM, V-REx, IRMv1; iki aileyle egit, ucuncude test. Tohum 60-64."""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
from pymatgen.core import Element
import torch as t, torch.nn as nn

pos = {}
for e in EL:
    z = Element(e).Z
    pos[e] = (7, z - 57 + 2) if 57 <= z <= 71 else (8, z - 89 + 2) if 89 <= z <= 103 else (Element(e).row - 1, Element(e).group - 1)
assert len(set(pos.values())) == len(EL)
IMG = np.zeros((len(N), 1, 9, 18), np.float32)
for j, e in enumerate(EL): IMG[:, 0, pos[e][0], pos[e][1]] = N[:, j]


def net():
    return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Flatten(),
                         nn.Linear(64 * 9 * 18, 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, 1)).to("cuda")


def train(method, a, env, seed):
    t.manual_seed(seed); rng = np.random.default_rng(seed); ym, ys = y[a].mean(), y[a].std()
    x = t.tensor(IMG[a], device="cuda"); v = t.tensor((y[a] - ym) / ys, dtype=t.float32, device="cuda")
    ids = [np.where(env == k)[0] for k in np.unique(env)]; m = net(); opt = t.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = int(np.ceil(len(a) / 256))
    for ep in range(60):
        m.train()
        for _ in range(steps):
            risks, pens = [], []
            for ix in ids:
                j = t.tensor(rng.choice(ix, 128), device="cuda"); w = t.tensor(1., device="cuda", requires_grad=True)
                r = ((m(x[j]).squeeze(1) * w - v[j]) ** 2).mean(); risks.append(r)
                if method == "IRM": pens.append(t.autograd.grad(r, w, create_graph=True)[0] ** 2)
            R_ = t.stack(risks); loss = R_.mean()
            if ep >= 10 and method == "VREx": loss = loss + 10 * R_.var(unbiased=False)
            if ep >= 10 and method == "IRM": loss = loss + 100 * t.stack(pens).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m, ym, ys


rows = []
for q in ("cuprate", "iron-based", "other"):
    a, b = np.where(fam != q)[0], np.where(fam == q)[0]; a = a[~np.isin(g[a], g[b])]
    for sd in range(60, 65):
        for meth in ("ERM", "VREx", "IRM"):
            t0 = time.time(); m, ym, ys = train(meth, a, fam[a], sd)
            with t.no_grad(): p = np.concatenate([m(t.tensor(IMG[b][i:i + 4096], device="cuda")).squeeze(1).cpu().numpy() for i in range(0, len(b), 4096)]) * ys + ym
            rows.append(dict(family=q, seed=sd, method=meth, rmse=rmse(p, y[b]), rmse_mean=rmse(np.full(len(b), y[a].mean()), y[b]), n=len(b), sec=time.time() - t0))
            print(rows[-1], flush=True)
        save(rows, "e21_cnn_tohum.csv")
T = pd.DataFrame(rows); T["ratio"] = T.rmse / T.rmse_mean
M = T.groupby(["family", "method"])[["rmse", "rmse_mean", "ratio"]].mean().reset_index(); M["rmse_sd"] = T.groupby(["family", "method"]).rmse.std().values; save(M, "e21_cnn.csv")
W = T.pivot_table(index=["family", "seed"], columns="method", values="rmse")
H = pd.DataFrame([dict(family=f, comp=f"{k}<ERM", wins=int((W.loc[f][k] < W.loc[f]["ERM"]).sum()), diff=float((W.loc[f][k] - W.loc[f]["ERM"]).mean())) for f in ("cuprate", "iron-based", "other") for k in ("VREx", "IRM")])
save(H, "e21_kazanc.csv"); print(M.round(3).to_string()); print(H.round(3).to_string())
