import sys, time, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
print("F %.3f D %.3f sqrt %.3f %.3f" % (F, D, F ** .5, D ** .5), stats(g[rep], y[rep]), pd.Series(fam).value_counts().to_dict(), "sira esit:", np.allclose(um.critical_temp, y))
a, b = gsplit(0)[0]
for m, k in (("LightGBM", {}), ("XGBoost", {}), ("XGBoost", dict(dev="cuda")), ("CatBoost", {}), ("CatBoost", dict(task_type="GPU")), ("RandomForest", {}), ("ExtraTrees", {}), ("MLP", {})):
    t0 = time.time()
    p = MODELS[m](seed=0, **k).fit(X[a], y[a]).predict(X[b])
    print(m, k, "%.3f  %.1fs" % (rmse(p, y[b]), time.time() - t0), flush=True)
