"""E15 (KESIFSEL, e14 top-10 gorulduktan sonra): oksijen katsayisi 1'e dusmus kuprat kayitlari ve grup ici bag (tie) sayimi."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
cu = fam == "cuprate"; O, Cu = um.O.to_numpy(), um.Cu.to_numpy(); cat_ = A.sum(1) - O
rows = []
for nm, k in (("cuprate rows with O = 1 exactly and at least 2 Cu", cu & (O == 1) & (Cu >= 2)), ("cuprate rows with O/Cu < 1", cu & (O / np.maximum(Cu, 1e-9) < 1)),
              ("cuprate rows with O = 1 and at least 4 cations", cu & (O == 1) & (cat_ >= 4)), ("remaining cuprates", cu & ~((O == 1) & (cat_ >= 4)))):
    r = k & rep; st = stats(g[r], y[r]) if r.sum() else {}
    rows.append(dict(kind=nm, n=int(k.sum()), n_rep=int(r.sum()), **{"g_" + a: b for a, b in st.items()}, part_F=float((np.nan_to_num(s2)[g[r]]).sum() / (F * rep.sum()))))
k = cu & (O == 1) & (cat_ >= 4); E = np.mean([(np.load(R + f"final05_oof/LightGBM_group_{s}.npz")["p"] - y) ** 2 for s in range(5)], 0)
rows.append(dict(kind="LightGBM grouped RMSE, O=1 and >=4 cations", n=int(k.sum()), part_F=float(np.sqrt(E[k].mean())))); rows.append(dict(kind="LightGBM grouped RMSE, other cuprates", n=int((cu & ~k).sum()), part_F=float(np.sqrt(E[cu & ~k].mean()))))
# baglar: Hamidieh tekrar satirlari sildi -> gruplarda ayni Tc gozlenmemeli
key = pd.DataFrame(dict(m=um.material, t=y)); t = key.duplicated().sum(); kk = pd.DataFrame(dict(g=g, t=y)); rows.append(dict(kind="rows equal in formula string and Tc", n=int(t))); rows.append(dict(kind="rows equal in 81 features and Tc", n=int(kk.duplicated().sum())))
big = np.where(n >= 10)[0]; rows.append(dict(kind="groups with ten or more rows", n=len(big), n_rep=int(sum(len(np.unique(y[g == q])) < n[q] for q in big))))
save(rows, "e15_oksijen.csv"); print(pd.DataFrame(rows).round(3).to_string())
