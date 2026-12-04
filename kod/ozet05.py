"""E1, E2, E5, E6, E7, E10, E11 ham csv/npz -> ozet csv (tex bunlardan)."""
import sys, glob, json, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
pd.set_option("display.width", 250)
ex = lambda f: os.path.exists(R + f)


def e1():
    rows = []
    for m in MODELS:
        fs = [q for q in glob.glob(R + f"e1_oof/{m}_2[012]_*.npz") if "tmp" not in q]
        if len(fs) < 15: print("e1 eksik", m, len(fs)); continue
        z = {}
        for f in fs: sd = int(os.path.basename(f)[:-4].split("_")[1]); z.setdefault(sd, []).append(np.load(f, allow_pickle=False))
        for sd, L in z.items():
            for nm in ("p", "p0"):
                e2_ = np.concatenate([(q[nm] - y[q["idx"]]) ** 2 for q in L]); ix = np.concatenate([q["idx"] for q in L]); r = rep[ix]
                rows.append(dict(model=m, seed=sd, cfg="tuned" if nm == "p" else "default", rmse=np.sqrt(e2_.mean()), rmse_rep=np.sqrt(e2_[r].mean()), rmse_single=np.sqrt(e2_[~r].mean()), share_F=F / e2_[r].mean(), share_D=D / e2_[r].mean(),
                                 t_tune=np.mean([q["t_tune"] for q in L]), t_fit=np.mean([q["t_fit"] for q in L]), t_pred=np.mean([q["t_pred"] for q in L])))
    if not rows: return
    T = pd.DataFrame(rows); save(T, "e1_tohum.csv"); M = T.groupby(["model", "cfg"]).agg(rmse=("rmse", "mean"), sd=("rmse", "std"), rmse_rep=("rmse_rep", "mean"), rmse_single=("rmse_single", "mean"), share_F=("share_F", "mean"), share_D=("share_D", "mean"), t_tune=("t_tune", "mean"), t_fit=("t_fit", "mean"), t_pred=("t_pred", "mean")).reset_index()
    save(M, "e1_ozet.csv"); print(M.round(3).to_string())


def e2():
    T = pd.read_csv(R + "e2_temsil.csv"); T["share_F"] = F / T.mse_rep; T["share_D"] = D / T.mse_rep; T["rmse_rep"] = np.sqrt(T.mse_rep)
    M = T.groupby(["rep", "model"])[["rmse", "mae", "rmse_rep", "rmse_single", "share_F", "share_D"]].mean().reset_index(); save(M, "e2_ozet.csv"); print(M.round(3).to_string())


def e5():
    T = pd.read_csv(R + "e5_kurasyon.csv"); Q = T.groupby(["model", "train", "eval", "seed"])[["sse", "sae", "m"]].sum().reset_index(); Q["rmse"] = np.sqrt(Q.sse / Q.m); Q["mae"] = Q.sae / Q.m
    M = Q.groupby(["model", "train", "eval"]).agg(rmse=("rmse", "mean"), sd=("rmse", "std"), mae=("mae", "mean"), m=("m", "mean")).reset_index(); save(M, "e5_ozet.csv"); print(M.pivot_table(index=["model", "train"], columns="eval", values="rmse").round(3).to_string())
    out = []
    for m, z in M.groupby("model"):
        a = z.pivot(index="train", columns="eval", values="rmse"); s = Q[Q.model == m].pivot_table(index=["train", "seed"], columns="eval", values="rmse")
        for rule in ("sd5", "sd5/2", "rsd20"):
            total = a.loc["mean", "mean"] - a.loc[rule, rule]; easing = a.loc["mean", "mean"] - a.loc["mean", rule]; train = a.loc["mean", rule] - a.loc[rule, rule]; real = a.loc["mean", "mean"] - a.loc[rule, "mean"]
            sg = int((s.loc["mean"]["mean"] > s.loc[rule]["mean"]).sum()); real_row = a.loc["mean", "rows"] - a.loc[rule, "rows"]
            out.append(dict(model=m, rule=rule, base=a.loc["mean", "mean"], apparent=a.loc[rule, rule], total_gain=total, easing=easing, training_on_filtered=train, gain_unfiltered=real, gain_unfiltered_rows=real_row, seeds_better_unfiltered=sg))
    O_ = pd.DataFrame(out); save(O_, "e5_ayristirma.csv"); print(O_.round(3).to_string())


def e6():
    T = pd.read_csv(R + "e6_gurultu.csv"); Q = T.groupby(["model", "kappa", "seed"])[["sse", "sae", "m", "sse_hi", "m_hi"]].sum().reset_index(); Q["rmse"] = np.sqrt(Q.sse / Q.m); Q["mae"] = Q.sae / Q.m; Q["rmse_hi"] = np.sqrt(Q.sse_hi / Q.m_hi)
    M = Q.groupby(["model", "kappa"]).agg(rmse=("rmse", "mean"), sd=("rmse", "std"), mae=("mae", "mean"), rmse_hi=("rmse_hi", "mean")).reset_index(); save(M, "e6_ozet.csv"); print(M.pivot(index="model", columns="kappa", values="rmse").round(3).to_string()); print(M.pivot(index="model", columns="kappa", values="mae").round(3).to_string())
    W = Q.pivot_table(index=["kappa", "seed"], columns="model", values="rmse"); print("RCN est < MSE group tohum:", (W["RCN estimated"] < W["MSE group"]).groupby("kappa").sum().to_dict(), "oracle:", (W["RCN oracle"] < W["MSE group"]).groupby("kappa").sum().to_dict())
    save((W.sub(W["MSE group"], axis=0)).reset_index(), "e6_fark.csv")


def e7():
    T = pd.read_csv(R + "e7_egri.csv"); T["excess"] = T.mse_rep - F; T["share_F"] = F / T.mse_rep; M = T.groupby(["model", "frac"])[["ntrain", "rmse", "mse_rep", "rmse_single", "excess", "share_F"]].mean().reset_index(); save(M, "e7_ozet.csv")
    for m, z in M.groupby("model"): print(m, "us: excess~N^%.3f  tum-mse~N^%.3f" % (np.polyfit(np.log(z.ntrain), np.log(z.excess), 1)[0], np.polyfit(np.log(z.ntrain), np.log(z.rmse ** 2), 1)[0]))
    print(M.round(3).to_string())


def e10():
    T = pd.read_csv(R + "e10_aralik.csv"); c = [k for k in T.columns if k.startswith("c_")]; Q = T.groupby(["alpha", "method", "seed"]).mean(numeric_only=True).reset_index(); M = Q.groupby(["alpha", "method"])[["cover", "width", "iscore"] + c].mean().reset_index(); save(M, "e10_ozet.csv"); print(M.round(3).to_string())
    W = Q.pivot_table(index=["alpha", "seed"], columns="method", values="iscore"); print("residual < replicate tohum/10:", (W["residual"] < W["replicate"]).groupby("alpha").sum().to_dict(), "residual<CQR:", (W["residual"] < W["CQR"]).groupby("alpha").sum().to_dict())


def e11():
    T = pd.read_csv(R + "e11_aile.csv"); M = T.groupby(["family", "model"])[["rmse", "rmse_mean", "F", "mse_rep", "share", "n"]].mean().reset_index(); save(M, "e11_ozet.csv"); print(M.round(3).to_string())


for k, f in (("e1", None), ("e2", "e2_temsil.csv"), ("e5", "e5_kurasyon.csv"), ("e6", "e6_gurultu.csv"), ("e7", "e7_egri.csv"), ("e10", "e10_aralik.csv"), ("e11", "e11_aile.csv")):
    if f is None or ex(f): print("=====", k); globals()[k]()
