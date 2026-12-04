import os
import numpy as np, pandas as pd
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analiz05.py"),encoding="utf8").read().split("rows=[];files")[0].replace("T.to_csv","T.round(6).to_csv"))
z=[np.load(B+f"/results/final05_oof/LightGBM_group_{s}.npz")["p"] for s in range(5)]; e2=np.mean([(y-p)**2 for p in z],0)
rep=n[g]>1; out=[]
for nm,k in (("all replicated",rep),("sd<=30 K",rep&(s[g]<=30)),("cuprate",rep&(fam=="cuprate")),("iron-based",rep&(fam=="iron-based")),("other",rep&(fam=="other"))):
    q=pd.factorize(g[k])[0]; f=floor(y[k],q); out.append(dict(subset=nm,rows=int(k.sum()),F=f["F"],mse=e2[k].mean(),share=f["F"]/e2[k].mean()))
print(pd.DataFrame(out).round(3).to_string()); pd.DataFrame(out).to_csv(B+"/results/tab_pay_altkume.csv",index=False)
# gap yapisi: en yuksek katki, ilk %1 grup payi
u=np.unique(g[rep]); SS=np.bincount(g,(y-m[g])**2); c=np.sort(SS[u]/np.maximum(n[u]-1,1)*n[u])[::-1]; print("ilk %1 grup F payi",round(c[:max(1,len(c)//100)].sum()/c.sum(),3),"ilk 10",round(c[:10].sum()/c.sum(),3))
print("ust sinir R2 (tekrarli satirlarin kendi varyansi):",round(1-floor(y,g)["F"]/y[rep].var(),4),"tum veri var", round(y.var(),1))
