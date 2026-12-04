import os
import numpy as np, pandas as pd, json, time, sys
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import spearmanr, wilcoxon
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d=pd.read_csv(B+"/dataset/superconductivity_464/train.csv")
X=d.iloc[:,:-1].to_numpy(float); y=d.critical_temp.to_numpy(float)
g=pd.factorize(pd.Series([tuple(r) for r in np.round(X,4)]))[0]
P=dict(n_estimators=600,learning_rate=.05,num_leaves=63,min_child_samples=10,subsample=.8,subsample_freq=1,colsample_bytree=.5,n_jobs=16,verbose=-1)
def fit(X_,y_,w=None,seed=0,**k): return LGBMRegressor(**{**P,**k},random_state=seed).fit(X_,y_,sample_weight=w)
def agg(X_,y_,g_):
    u,ix,inv,n=np.unique(g_,return_index=True,return_inverse=True,return_counts=True)
    m=np.bincount(inv,y_)/n; ss=np.bincount(inv,(y_-m[inv])**2); return X_[ix],m,n,np.where(n>1,ss/np.maximum(n-1,1),np.nan)
def vmodel(Xg,n,s2,seed):
    k=n>1; return fit(Xg[k],np.log(s2[k]+.01),w=np.minimum(n[k]-1,10),seed=seed,n_estimators=200,num_leaves=15)
def rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))
rows=[]; h2=[]
for seed in range(5):
    rng=np.random.default_rng(seed); ug=rng.permutation(g.max()+1); G=ug[g]
    for nm,sp in(("random",KFold(5,shuffle=True,random_state=seed).split(X)),("group",GroupKFold(5,shuffle=True,random_state=seed).split(X,y,G))):
        for f,(a,b) in enumerate(sp):
            Xa,ya,Xb,yb=X[a],y[a],X[b],y[b]; seen=np.isin(g[b],g[a])
            Xg,m,n,s2=agg(Xa,ya,g[a]); tx,tm,tn,ts=agg(Xb,yb,g[b])
            preds={}
            preds["mean"]=np.full(len(b),ya.mean())
            preds["kNN1"]=make_pipeline(StandardScaler(),KNeighborsRegressor(1)).fit(Xa,ya).predict(Xb)
            preds["MSE"]=fit(Xa,ya,seed=seed).predict(Xb)
            if nm=="group":
                preds["MAE"]=fit(Xa,ya,seed=seed,objective="l1").predict(Xb)
                preds["Huber5"]=fit(Xa,ya,seed=seed,objective="huber",alpha=5.).predict(Xb)
                preds["Huber15"]=fit(Xa,ya,seed=seed,objective="huber",alpha=15.).predict(Xb)
                preds["Fair"]=fit(Xa,ya,seed=seed,objective="fair").predict(Xb)
                preds["grupMSE"]=fit(Xg,m,seed=seed).predict(Xb)
                preds["grupMSE_n"]=fit(Xg,m,w=n,seed=seed).predict(Xb)
                vm=vmodel(Xg,n,s2,seed); v=np.exp(vm.predict(Xg))
                # tau2: ic grup-CV artigindan, gurultu cikarilarak
                oof=np.zeros(len(m)); 
                for p,q in KFold(3,shuffle=True,random_state=seed).split(Xg): oof[q]=fit(Xg[p],m[p],seed=seed).predict(Xg[q])
                r2=(m-oof)**2; 
                # log-varyans egilimi duzeltmesi: ortalama s2 ile esle
                v*=np.nanmean(s2)/np.mean(v[n>1]); tau2=max(np.mean(r2-v/n),1.)
                w=1/(tau2+v/n); preds["RCN"]=fit(Xg,m,w=w/w.mean(),seed=seed).predict(Xb)
                wp=1/(tau2+rng.permutation(v)/n); preds["RCN-perm"]=fit(Xg,m,w=wp/wp.mean(),seed=seed).predict(Xb)
                rv=np.exp(fit(Xg,np.log(r2+.01),seed=seed,n_estimators=200,num_leaves=15).predict(Xg)); rv*=r2.mean()/rv.mean()
                wr=1/(rv+1); preds["artikAgirlik"]=fit(Xg,m,w=wr/wr.mean(),seed=seed).predict(Xb)
                k=tn>1; pv=vm.predict(tx[k]); lv=np.log(ts[k]+.01)
                # kontrol: yalniz ogrenilen Tc tahminiyle siralama
                h2.append(dict(seed=seed,fold=f,rho=spearmanr(pv,lv)[0],rho_Tc=spearmanr(preds["grupMSE"][np.unique(g[b],return_index=True)[1]][k],lv)[0],n=int(k.sum())))
            u,ix=np.unique(g[b],return_index=True); hi=tm>=77
            for k_,p in preds.items():
                pg=p[ix]
                rows.append(dict(split=nm,seed=seed,fold=f,model=k_,rmse_ham=rmse(p,yb),mae_ham=float(np.abs(p-yb).mean()),
                  rmse_grup=rmse(pg,tm),mae_grup=float(np.abs(pg-tm).mean()),rmse_hi=rmse(pg[hi],tm[hi]),mae_hi=float(np.abs(pg[hi]-tm[hi]).mean()),
                  rmse_seen=rmse(p[seen],yb[seen]) if seen.any() else None,rmse_unseen=rmse(p[~seen],yb[~seen]) if (~seen).any() else None,seen=float(seen.mean())))
    print("seed",seed,flush=True)
R=pd.DataFrame(rows); R.to_csv(B+"/results/pilot05_folds.csv",index=False); H=pd.DataFrame(h2); H.to_csv(B+"/results/pilot05_h2.csv",index=False)
print(R.groupby(["split","model"]).mean(numeric_only=True).drop(columns=["seed","fold"]).round(3).to_string()); print(H.mean().round(3).to_string())
G=R[R.split=="group"].groupby(["model","seed"])[["rmse_grup","mae_grup","rmse_hi"]].mean()
for c in G.columns:
    t=G[c].unstack(); print(c,{m:round(float((t.loc["grupMSE"]-t.loc[m]).mean()),3) for m in t.index}, "RCN>perm tohum:",int((t.loc["RCN"]<t.loc["RCN-perm"]).sum()),"/5")
