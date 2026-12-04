"""E3 simulasyon, E4 duyarlilik, E13 yarivariogram, E14 tanimlayicilar (ogrenici egitimi yok, E14 haric kucuk LGBM)."""
import sys, time, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors


def e3():
    rows = []; rng = np.random.default_rng(1); SZ = n[n > 1]
    for nm in ("homoscedastic", "heteroscedastic", "heavy-tailed", "size-correlated"):
        est = {k: [] for k in ("F", "pooled", "median2", "D", "true", "lo", "hi")}; G = 600
        for rp in range(500):
            c = rng.choice(SZ, G)
            if nm == "homoscedastic": sg = np.full(G, 8.)
            else: sg = np.exp(rng.normal(np.log(2.), 1.2, G))
            if nm == "size-correlated": sg = sg * np.sqrt(c / c.mean())
            lab = np.repeat(np.arange(G), c); z = rng.standard_t(3, len(lab)) / np.sqrt(3) if nm == "heavy-tailed" else rng.standard_normal(len(lab))
            yy = sg[lab] * z; st = stats(lab, yy)
            est["true"].append((c * sg ** 2).sum() / c.sum()); est["F"].append(st["F"]); est["pooled"].append(st["pooled"]); est["median2"].append(st["med_sd"] ** 2); est["D"].append(st["D"])
            m = np.bincount(lab, yy) / c; v = np.bincount(lab, (yy - m[lab]) ** 2) / (c - 1)
            if rp < 200:
                bs = [];
                for _ in range(400):
                    k = rng.integers(0, G, G); bs.append((c[k] * v[k]).sum() / c[k].sum())
                lo, hi = np.quantile(bs, [.025, .975]); est["lo"].append(lo); est["hi"].append(hi)
        t = np.array(est["true"]); cov = np.mean((np.array(est["lo"]) <= t[:200]) & (t[:200] <= np.array(est["hi"])))
        rows.append(dict(scenario=nm, true=t.mean(), **{k: np.mean(est[k]) for k in ("F", "pooled", "median2", "D")}, **{"bias_" + k: np.mean(np.array(est[k]) - t) / t.mean() for k in ("F", "pooled", "median2", "D")}, boot_cover=cov)); print(rows[-1], flush=True)
    save(rows, "e3_simulasyon.csv")


def e4():
    rows = []; r = n > 1; c, ss = n[r], SS[r]; base = np.repeat
    for q in (1, 2, 5, np.inf):
        v = ss / c if np.isinf(q) else q * ss / (q * c - 1)
        rows.append(dict(kind="removed exact repeats, r=%s" % ("inf" if np.isinf(q) else int(q)), F=(c * v).sum() / c.sum()))
    # gruptan en uc satiri cikar (n>=3)
    keep = np.ones(len(y), bool)
    dev = np.abs(y - gm[g]); o = pd.DataFrame(dict(g=g, dev=dev)); ix = o[n[g] >= 3].groupby("g").dev.idxmax().to_numpy(); keep[ix] = False
    st = stats(g[keep & rep], y[keep & rep]); rows.append(dict(kind="most extreme row dropped in groups of three or more", **st))
    st = stats(g[rep & (n[g] >= 3)], y[rep & (n[g] >= 3)]); rows.append(dict(kind="groups of three or more only", **st))
    st = stats(g[rep & (n[g] == 2)], y[rep & (n[g] == 2)]); rows.append(dict(kind="groups of two only", **st))
    st = stats(g[rep & (y > 0)], np.log(y[rep & (y > 0)] + 1)); rows.append(dict(kind="log(1+Tc) target", **st))
    for q in ("cuprate", "iron-based", "other"):
        k = rep & (fam == q); rows.append(dict(kind="family " + q, **stats(g[k], y[k])))
    # bolme bootstrap CI
    rng = np.random.default_rng(0); U = np.where(r)[0]; w = n * np.nan_to_num(s2)
    b = [(w[k].sum() / n[k].sum(), SS[k].sum() / n[k].sum()) for k in (rng.choice(U, len(U)) for _ in range(2000))]
    qF = np.quantile([x[0] for x in b], [.025, .975]); qD = np.quantile([x[1] for x in b], [.025, .975])
    rows.append(dict(kind="F bootstrap 95%", F=F, lo=qF[0], hi=qF[1])); rows.append(dict(kind="D bootstrap 95%", F=D, lo=qD[0], hi=qD[1]))
    sg = np.sqrt(np.nan_to_num(s2[U])); rows.append(dict(kind="share of groups with sd above 5", F=float((sg > 5).mean()), rows=int(n[U][sg > 5].sum())))
    print(pd.DataFrame(rows).round(3).to_string()); save(rows, "e4_duyarlilik.csv")


def e13():
    """Grup ortalamalari/tek satirlar arasi yarivaryans, L1 kesir uzakligina gore; 0-uzaklik replika degeri ayri."""
    rows = []; u, ix = np.unique(g, return_index=True); rng = np.random.default_rng(0)
    pick = np.array([rng.choice(np.where(g == k)[0]) if n[k] > 1 else ix[k] for k in u]) if False else ix  # her bilesimden ilk satir
    Z = N[pick]; yy = y[pick]; ff = fam[pick]; nr = n[u] > 1
    nb = NearestNeighbors(n_neighbors=16, metric="manhattan").fit(Z); dist, idx = nb.kneighbors(Z)
    dd, jj = dist[:, 1:].ravel(), idx[:, 1:].ravel(); ii = np.repeat(np.arange(len(u)), 15)
    ok = ii < jj; pr = pd.DataFrame(dict(d=dd[ok], sq=.5 * (yy[ii[ok]] - yy[jj[ok]]) ** 2, f=np.where(ff[ii[ok]] == ff[jj[ok]], ff[ii[ok]], "mixed"), single=~(nr[ii[ok]] | nr[jj[ok]]))).drop_duplicates()
    edges = [0, .002, .005, .01, .02, .04, .08, .16, .4]; pr["bin"] = pd.cut(pr.d, edges, include_lowest=False)
    for s_ in ("all", "cuprate", "iron-based", "other"):
        for sg in (False, True):
            q = pr if s_ == "all" else pr[pr.f == s_]; q = q[q.single] if sg else q
            for b_, r_ in q.groupby("bin", observed=True): rows.append(dict(subset=s_, singles_only=sg, lo=b_.left, hi=b_.right, d_mean=r_.d.mean(), semivar=r_.sq.mean(), pairs=len(r_)))
    save(rows, "e13_variogram.csv"); print(pd.DataFrame(rows).query("subset=='all'").round(3).to_string())


def e14():
    u = np.where(n > 1)[0]; ix = np.array([np.argmax(g == k) for k in u]); sdg = np.sqrt(np.nan_to_num(s2[u])); q = um.iloc[ix]; Y = np.log(sdg + .1)
    ox = q.O.to_numpy(); intox = (np.abs(ox - np.round(ox)) < 1e-6)
    D_ = pd.DataFrame(dict(n=n[u], tc=gm[u], nel=(A[ix] > 0).sum(1), oxygen=ox / A[ix].sum(1), int_ox=intox & (ox > 0), has_ox=ox > 0, family=fam[ix], sd=sdg, contrib=n[u] * np.nan_to_num(s2[u]), formula=q.material.to_numpy()))
    rows = []
    for k in ("n", "tc", "nel", "oxygen"): r, p = spearmanr(D_[k], D_.sd); rows.append(dict(covariate=k, rho=r, p=p))
    for f in ("cuprate", "iron-based", "other"):
        z = D_[D_.family == f]; r, p = spearmanr(z.tc, z.sd); rows.append(dict(covariate="tc within " + f, rho=r, p=p))
        z2 = z[z.has_ox]
        if len(z2) > 30: rows.append(dict(covariate="integer oxygen, sd median " + f, rho=float(z2[z2.int_ox].sd.median()), p=float(z2[~z2.int_ox].sd.median()), n_int=int(z2.int_ox.sum()), n_frac=int((~z2.int_ox).sum())))
    save(rows, "e14_tanim.csv"); print(pd.DataFrame(rows).round(4).to_string())
    T = D_.sort_values("contrib", ascending=False).head(10).copy(); T["share_F"] = T.contrib / D_.contrib.sum()
    T["vals"] = [";".join("%g" % v for v in np.sort(y[g == u[i]])) for i in T.index]; T.to_csv(R + "e14_top10.csv", index=False); print(T.drop(columns=["contrib"]).round(3).to_string())
    c = np.sort(D_.contrib.to_numpy())[::-1]; cum = np.cumsum(c) / c.sum(); np.savez(R + "e14_lorenz.npz", cum=cum)
    print("ilk %1", cum[int(.01 * len(c)) - 1], "ilk %10", cum[int(.1 * len(c)) - 1]); D_.to_csv(R + "e14_gruplar.csv", index=False)


for k in sys.argv[1:]: globals()[k]()
