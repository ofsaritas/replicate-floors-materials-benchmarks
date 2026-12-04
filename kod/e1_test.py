"""E1: ayarli - varsayilan RMSE farki. Esli grup-bootstrap (tohum ortalamali kare hata), Nadeau-Bengio (15 kat), Holm (6 ogrenici)."""
import sys, glob, json, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
from scipy.stats import t as tdist

n = np.bincount(g); rows = []; rng = np.random.default_rng(2)
sumg = lambda v: np.bincount(g, weights=v, minlength=len(n))
BS = [rng.choice(len(n), len(n)) for _ in range(4000)]
for m in MODELS:
    fs = sorted(q for q in glob.glob(R + f"e1_oof/{m}_2[012]_*.npz") if "tmp" not in q)
    if len(fs) < 15: continue
    Et = np.zeros(len(y)); Ed = np.zeros(len(y)); fd = []; same = 0; sd_win = {}
    for f in fs:
        q = np.load(f); i = q["idx"]; Et[i] += (q["p"] - y[i]) ** 2 / 3; Ed[i] += (q["p0"] - y[i]) ** 2 / 3
        fd.append(rmse(q["p"], y[i]) - rmse(q["p0"], y[i])); same += float(q["inner_best"]) >= float(q["inner_default"])
    fd = np.array(fd); tv = fd.mean() / np.sqrt((1 / 15 + 1 / 4) * fd.var(ddof=1)); pn = 2 * tdist.sf(abs(tv), 14)
    gt, gd = sumg(Et), sumg(Ed); dd = np.array([np.sqrt(gt[b].sum() / n[b].sum()) - np.sqrt(gd[b].sum() / n[b].sum()) for b in BS])
    lo, hi = np.quantile(dd, [.025, .975]); pv = min(1, 2 * min((1 + (dd >= 0).sum()) / (len(dd) + 1), (1 + (dd <= 0).sum()) / (len(dd) + 1)))
    T = pd.read_csv(R + "e1_tohum.csv"); T = T[T.model == m].pivot(index="seed", columns="cfg", values="rmse")
    rows.append(dict(model=m, diff=np.sqrt(Et.mean()) - np.sqrt(Ed.mean()), lo=lo, hi=hi, p_boot=pv, p_nb=pn, seed_wins=int((T.tuned < T.default).sum()), default_kept=int(same)))
A = pd.DataFrame(rows)
for c in ("p_boot", "p_nb"):
    p = A[c].to_numpy(); o = np.argsort(p); h = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]); ph = np.empty(len(p)); ph[o] = np.minimum(h, 1); A[c + "_holm"] = ph
save(A, "e1_test.csv"); print(A.round(4).to_string())
