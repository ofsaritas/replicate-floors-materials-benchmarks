"""floor_audit: replicate-floor audit of out-of-fold predictions for any regression benchmark.

Usage
    from floor_audit import floor_audit
    tab = floor_audit(y, groups, {"LightGBM": [p_seed0, p_seed1], "XGBoost": [...]}, reference="Training mean")

y        targets, shape (N,)
groups   identifier of identical inputs (composition), shape (N,)
preds    name -> list of out-of-fold prediction arrays (one per seed), each shape (N,)
reference  name in preds used as baseline for skill (an out-of-fold training mean is the intended choice)

Quantities on replicated rows (groups with at least two rows):
    D      within-group mean square, a lower bound for every function of the input
    F      row-weighted unbiased group variance, an estimate of the loss for a new report
    MSE    squared error of a learner, averaged over seeds in squared error
    E      MSE - D, the part that a better function of the input could remove
    S      1 - MSE / MSE_ref, ordinary skill
    S_D    (MSE_ref - MSE) / (MSE_ref - D), share of the attainable reduction that is achieved
    S_F    (MSE_ref - MSE) / (MSE_ref - F)
Intervals: percentile group bootstrap over replicated groups. Only numpy and pandas are needed.
"""
import numpy as np
import pandas as pd


def floor_audit(y, groups, preds, reference=None, n_boot=2000, seed=7, level=.95):
    y = np.asarray(y, float)
    g = pd.factorize(pd.Series(list(groups)) if np.ndim(groups) > 1 else pd.Series(groups))[0]
    n = np.bincount(g); G = len(n); rep = n[g] > 1
    gm = np.bincount(g, y) / n; ss = np.bincount(g, (y - gm[g]) ** 2)
    s2 = np.where(n > 1, ss / np.maximum(n - 1, 1), 0.0)
    U = np.where(n > 1)[0]
    if len(U) == 0:
        raise ValueError("no replicated groups")
    nr, ssr, wF = n[U], ss[U], (n * s2)[U]
    D, F = ssr.sum() / nr.sum(), wF.sum() / nr.sum()
    # squared error per group, averaged over seeds
    GE = {m: np.bincount(g, np.mean([(np.asarray(p, float) - y) ** 2 for p in ps], 0), minlength=G) for m, ps in preds.items()}
    ER = {m: np.mean([(np.asarray(p, float) - y) ** 2 for p in ps], 0) for m, ps in preds.items()}
    rng = np.random.default_rng(seed); B = [rng.integers(0, len(U), len(U)) for _ in range(n_boot)]
    a = (1 - level) / 2
    rows = []
    for m in preds:
        e = GE[m][U]; mse = e.sum() / nr.sum()
        r = dict(learner=m, rmse_all=np.sqrt(ER[m].mean()), rmse_rep=np.sqrt(mse), rmse_single=np.sqrt(ER[m][~rep].mean()) if (~rep).any() else np.nan,
                 mse_rep=mse, D=D, F=F, rmse_ceiling=np.sqrt(D), E=mse - D, share_D=D / mse, share_F=F / mse)
        bE = np.array([(e[b].sum() - ssr[b].sum()) / nr[b].sum() for b in B])
        r["E_lo"], r["E_hi"] = np.quantile(bE, [a, 1 - a])
        if reference is not None:
            e0 = GE[reference][U]; m0 = e0.sum() / nr.sum()
            r.update(S=1 - mse / m0, S_D=(m0 - mse) / (m0 - D), S_F=(m0 - mse) / (m0 - F))
            bs = np.array([((e0[b].sum() - e[b].sum()) / (e0[b].sum() - ssr[b].sum()), (e0[b].sum() - e[b].sum()) / (e0[b].sum() - wF[b].sum()), 1 - e[b].sum() / e0[b].sum()) for b in B])
            q = np.quantile(bs, [a, 1 - a], axis=0)
            r.update(S_D_lo=q[0, 0], S_D_hi=q[1, 0], S_F_lo=q[0, 1], S_F_hi=q[1, 1], S_lo=q[0, 2], S_hi=q[1, 2])
        rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs.update(rows=len(y), rep_rows=int(rep.sum()), rep_groups=len(U))
    return out
