"""OOF tahminlerinden tablolar. Tum sayilar results/*.csv ve results/numbers.json; tex bunlardan uretilir."""
import numpy as np, pandas as pd, json, glob, os
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S=B+"/dataset/superconductivity_464"; R=B+"/results/"
d=pd.read_csv(S+"/train.csv"); um=pd.read_csv(S+"/unique_m.csv"); X=d.iloc[:,:-1].to_numpy(float); y=d.critical_temp.to_numpy(float)
el=[c for c in um.columns if c not in("critical_temp","material")]; A=um[el].to_numpy(float); N=A/A.sum(1,keepdims=True)
keys={"81-feature":pd.factorize(pd.Series([tuple(r) for r in np.round(X,4)]))[0],"formula string":pd.factorize(um.material)[0],"normalised composition":pd.factorize(pd.Series([tuple(r) for r in np.round(N,4)]))[0]}
g=keys["81-feature"]; NUM={}
def floor(yy,gg):
    n=np.bincount(gg); m=np.bincount(gg,yy)/np.maximum(n,1); ss=np.bincount(gg,(yy-m[gg])**2); r=n>1
    s2=ss[r]/(n[r]-1); F=(n[r]*s2).sum()/n[r].sum(); return dict(satir=int(n[r].sum()),grup=int(r.sum()),F=F,sd=np.sqrt(F),sd_pooled=np.sqrt(ss[r].sum()/(n[r]-1).sum()),medyan_sd=float(np.median(np.sqrt(s2))))
T=[]
for k,v in keys.items(): T.append(dict(variant="grouping: "+k,**floor(y,v)))
n=np.bincount(g); m=np.bincount(g,y)/n; s=np.sqrt(np.bincount(g,(y-m[g])**2)/np.maximum(n-1,1)); bad=s[g]>30
T.append(dict(variant="81-feature, groups with sd>30 K removed",**floor(y[~bad],pd.factorize(g[~bad])[0])))
dup=d.round(4).duplicated().to_numpy(); T.append(dict(variant="81-feature, exact duplicate rows removed",**floor(y[~dup],pd.factorize(g[~dup])[0])))
cu=((um.Cu>0)&(um.O>0)).to_numpy(); fe=((um.Fe>0)&((um.As>0)|(um.Se>0)|(um.P>0)|(um.Te>0)|(um.S>0))).to_numpy(); fam=np.where(cu,"cuprate",np.where(fe,"iron-based","other"))
for f in("cuprate","iron-based","other"): T.append(dict(variant="family: "+f,**floor(y[fam==f],pd.factorize(g[fam==f])[0])))
T=pd.DataFrame(T); T.to_csv(R+"/tab_taban.csv",index=False); print(T.round(3).to_string())
rows=[];files=sorted(glob.glob(R+"/final05_oof/*.npz"))
rep=n[g]>1; fl=floor(y,g); rng=np.random.default_rng(0); U=np.unique(g[rep]); boots=[rng.choice(U,len(U)) for _ in range(1000)] if True else []
ss=np.bincount(g,(y-m[g])**2); 
for f in files:
    nm,sp,sd=os.path.basename(f)[:-4].rsplit("_",2); z=np.load(f); p,seen=z["p"],z["seen"]; e2=(y-p)**2
    row=dict(model=nm,split=sp,seed=int(sd),rmse=np.sqrt(e2.mean()),mae=np.abs(y-p).mean(),r2=1-e2.mean()/y.var(),rmse_rep=np.sqrt(e2[rep].mean()),rmse_tek=np.sqrt(e2[~rep].mean()),rmse_seen=np.sqrt(e2[seen].mean()) if seen.any() else np.nan,rmse_unseen=np.sqrt(e2[~seen].mean()),pay=fl["F"]/e2[rep].mean())
    if sp=="group" and int(sd)==0:
        G_mse=np.bincount(g,e2,minlength=len(n)); sg=ss/np.maximum(n-1,1)*n
        bs=[sg[b].sum()/G_mse[b].sum() for b in boots]; row.update(pay_lo=np.quantile(bs,.025),pay_hi=np.quantile(bs,.975))
    rows.append(row)
P=pd.DataFrame(rows); P.to_csv(R+"/tab_modeller_tohum.csv",index=False)
M=P.groupby(["model","split"]).agg(rmse=("rmse","mean"),rmse_sd=("rmse","std"),mae=("mae","mean"),r2=("r2","mean"),rmse_rep=("rmse_rep","mean"),rmse_tek=("rmse_tek","mean"),rmse_seen=("rmse_seen","mean"),rmse_unseen=("rmse_unseen","mean"),pay=("pay","mean"),n=("seed","size")).reset_index(); M.to_csv(R+"/tab_modeller.csv",index=False); print(M.round(3).to_string())
B0=P[P.split=="group"].dropna(subset=["pay_lo"])[["model","pay","pay_lo","pay_hi"]]; B0.to_csv(R+"/tab_pay_ci.csv",index=False); print(B0.round(3).to_string())
json.dump(dict(n=len(y),gruplar=int(len(n)),tekrarli_satir=int(rep.sum()),tekrarli_grup=int((n>1).sum())),open(R+"/numbers.json","w"))
