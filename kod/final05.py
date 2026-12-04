import numpy as np, pandas as pd, os
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.model_selection import KFold, GroupKFold
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S=B+"/dataset/superconductivity_464"
d=pd.read_csv(S+"/train.csv"); um=pd.read_csv(S+"/unique_m.csv"); X=d.iloc[:,:-1].to_numpy(float); y=d.critical_temp.to_numpy(float)
g=pd.factorize(pd.Series([tuple(r) for r in np.round(X,4)]))[0]
M={"LightGBM":lambda s:LGBMRegressor(n_estimators=600,learning_rate=.05,num_leaves=63,min_child_samples=10,subsample=.8,subsample_freq=1,colsample_bytree=.5,n_jobs=6,verbose=-1,random_state=s),
 "XGBoost":lambda s:XGBRegressor(n_estimators=600,learning_rate=.05,max_depth=8,subsample=.8,colsample_bytree=.5,tree_method="hist",n_jobs=6,random_state=s),
 "CatBoost":lambda s:CatBoostRegressor(iterations=1500,learning_rate=.05,depth=8,thread_count=6,verbose=0,allow_writing_files=False,random_seed=s),
 "RandomForest":lambda s:RandomForestRegressor(400,max_features=.33,n_jobs=6,random_state=s),"ExtraTrees":lambda s:ExtraTreesRegressor(400,max_features=.33,n_jobs=6,random_state=s)}
out=B+"/results/final05_oof"; os.makedirs(out,exist_ok=True)
for s in range(5):
    for sn,sp in(("random",list(KFold(5,shuffle=True,random_state=s).split(X))),("group",list(GroupKFold(5,shuffle=True,random_state=s).split(X,y,np.random.default_rng(s).permutation(g.max()+1)[g])))):
        for m,mk in M.items():
            f=fr"{out}/{m}_{sn}_{s}.npz"
            if os.path.exists(f): continue
            o=np.zeros(len(y)); seen=np.zeros(len(y),bool)
            for a,b in sp: o[b]=mk(s).fit(X[a],y[a]).predict(X[b]); seen[b]=np.isin(g[b],g[a])
            np.savez(f+".tmp.npz",p=o,seen=seen); os.replace(f+".tmp.npz",f); print(m,sn,s,"%.3f"%np.sqrt(np.mean((o-y)**2)),flush=True)
