import os
import numpy as np, pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d=pd.read_csv(B+"/dataset/superconductivity_464/train.csv"); X=d.iloc[:,:-1].to_numpy(float); y=d.critical_temp.to_numpy(float)
g=pd.factorize(pd.Series([tuple(r) for r in np.round(X,4)]))[0]
P=dict(n_estimators=600,learning_rate=.05,num_leaves=63,min_child_samples=10,subsample=.8,subsample_freq=1,colsample_bytree=.5,n_jobs=8,verbose=-1)
def fit(X_,y_,w=None,seed=0,**k): return LGBMRegressor(**{**P,**k},random_state=seed).fit(X_,y_,sample_weight=w)
small=dict(n_estimators=200,num_leaves=15)
def agg(X_,y_,g_):
    u,ix,inv,n=np.unique(g_,return_index=True,return_inverse=True,return_counts=True); m=np.bincount(inv,y_)/n
    return X_[ix],m,n,np.where(n>1,np.bincount(inv,(y_-m[inv])**2)/np.maximum(n-1,1),np.nan)
AL=.1
def Q(s): n=len(s); return np.sort(s)[min(n-1,int(np.ceil((n+1)*(1-AL)))-1)]
def wink(y,l,u): return (u-l)+2/AL*np.maximum(l-y,0)+2/AL*np.maximum(y-u,0)
rows=[];dec=[]
for seed in range(10,15):
    rng=np.random.default_rng(seed); G=rng.permutation(g.max()+1)[g]
    for f,(a,b) in enumerate(GroupKFold(5,shuffle=True,random_state=seed).split(X,y,G)):
        i,j=next(GroupShuffleSplit(1,test_size=.25,random_state=seed).split(a,groups=G[a])); t,c=a[i],a[j]
        Xg,m,n,s2=agg(X[t],y[t],g[t]); mdl=fit(Xg,m,seed=seed); pc,pb=mdl.predict(X[c]),mdl.predict(X[b])
        oof=np.zeros(len(m))
        for p,q in KFold(3,shuffle=True,random_state=seed).split(Xg): oof[q]=fit(Xg[p],m[p],seed=seed).predict(Xg[q])
        r=np.abs(m-oof); k=n>1
        vm=fit(Xg[k],np.log(s2[k]+.01),w=np.minimum(n[k]-1,10),seed=seed,**small); cal=np.nanmean(s2)/np.exp(vm.predict(Xg[k])).mean()
        V=lambda Z: np.exp(vm.predict(Z))*cal; tau2=max(np.mean(r**2-V(Xg)/n),1.)
        rm=fit(Xg,np.log(r+.1),seed=seed,**small); sr=lambda Z: np.exp(rm.predict(Z))
        sigs={"sabit":(np.ones(len(c)),np.ones(len(b))),"artik-olcekli":(sr(X[c]),sr(X[b])),"tekrar-olcekli":(np.sqrt(tau2+V(X[c])),np.sqrt(tau2+V(X[b])))}
        sigs["tekrar-perm"]=(rng.permutation(sigs["tekrar-olcekli"][0]),rng.permutation(sigs["tekrar-olcekli"][1]))
        vt=V(X[b]); terc=np.digitize(vt,np.quantile(vt,[1/3,2/3]))
        out={nm:(pb-Q(np.abs(y[c]-pc)/sc)*sb,pb+Q(np.abs(y[c]-pc)/sc)*sb) for nm,(sc,sb) in sigs.items()}
        lo,hi=fit(X[t],y[t],seed=seed,objective="quantile",alpha=AL/2),fit(X[t],y[t],seed=seed,objective="quantile",alpha=1-AL/2)
        qe=Q(np.maximum(lo.predict(X[c])-y[c],y[c]-hi.predict(X[c]))); out["CQR"]=(lo.predict(X[b])-qe,hi.predict(X[b])+qe)
        for nm,(l,u) in out.items():
            cov=(y[b]>=l)&(y[b]<=u); rows.append(dict(seed=seed,fold=f,model=nm,kapsama=cov.mean(),genislik=(u-l).mean(),winkler=wink(y[b],l,u).mean(),
               kaps_dusukG=cov[terc==0].mean(),kaps_ortaG=cov[terc==1].mean(),kaps_yuksekG=cov[terc==2].mean(),kaps_77K=cov[y[b]>=77].mean()))
        # ayristirma: tekrarli test gruplari (satir duzeyi)
        inv=np.unique(g[b],return_inverse=True)[1]; nb=np.bincount(inv); K=nb[inv]>1; mu=(np.bincount(inv,y[b])/nb)[inv]
        pure=((y[b]-mu)[K]**2).sum()/(K.sum()-len(np.unique(inv[K]))); dec.append(dict(seed=seed,fold=f,mse=((y[b]-pb)[K]**2).mean(),saf=pure,pay=pure/((y[b]-pb)[K]**2).mean(),tekrarsiz_rmse=np.sqrt(((y[b]-pb)[~K]**2).mean()),tekrarli_rmse=np.sqrt(((y[b]-pb)[K]**2).mean())))
    print("seed",seed,flush=True)
R=pd.DataFrame(rows);R.to_csv(B+"/results/pilot05b_folds.csv",index=False);E=pd.DataFrame(dec);E.to_csv(B+"/results/pilot05b_ayristirma.csv",index=False)
print(R.groupby("model").mean(numeric_only=True).drop(columns=["seed","fold"]).round(3).to_string()); print(E.mean().round(3).to_string())
w=R.groupby(["model","seed"]).winkler.mean().unstack(); print(w.round(3).to_string())
for o in w.index:
    if o!="tekrar-olcekli": print("tekrar-olcekli <",o,int((w.loc["tekrar-olcekli"]<w.loc[o]).sum()),"/5")
