"""Bilinen sigma ile taban formulu yansiz mi; kusursuz tahminci MSE'sine esit mi?"""
import numpy as np
r=np.random.default_rng(1); res=[]
for t in range(200):
    n=r.choice([1,2,3,5,20],size=2000,p=[.6,.25,.1,.04,.01]); s=np.exp(r.normal(0,1,2000)); g=np.repeat(np.arange(2000),n)
    mu=r.normal(0,30,2000); y=mu[g]+s[g]*r.normal(size=len(g)); m=np.bincount(g,y)/n; ss=np.bincount(g,(y-m[g])**2); k=n>1
    F=(n[k]*ss[k]/(n[k]-1)).sum()/n[k].sum(); K=k[g]; res.append((F,np.mean(((y-mu[g])**2)[K]),(n[k]*s[k]**2).sum()/n[k].sum()))
print("F ort, kusursuz MSE ort, gercek:",np.mean(res,0).round(3)); assert abs(np.mean(res,0)[0]/np.mean(res,0)[2]-1)<.03
