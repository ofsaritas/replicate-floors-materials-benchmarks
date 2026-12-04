"""E1 esit butceli ic ice ayar. Kullanim: e1_ayar.py LightGBM ExtraTrees ... ; kat bazli kayit, devam edebilir."""
import sys, time, json, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak05 import *
import optuna; optuna.logging.set_verbosity(optuna.logging.ERROR)
O = R + "e1_oof/"; os.makedirs(O, exist_ok=True)
TR = int(os.environ.get("TRIALS", "20")); SEEDS = [int(s) for s in os.environ.get("SEEDS", "20,21,22").split(",")]
SP = {
    "LightGBM": lambda t: dict(n_estimators=t.suggest_int("n_estimators", 200, 1500), learning_rate=t.suggest_float("learning_rate", .01, .2, log=True), num_leaves=t.suggest_int("num_leaves", 15, 255, log=True),
                               min_child_samples=t.suggest_int("min_child_samples", 2, 50, log=True), subsample=t.suggest_float("subsample", .5, 1), colsample_bytree=t.suggest_float("colsample_bytree", .1, 1), reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True)),
    "XGBoost": lambda t: dict(n_estimators=t.suggest_int("n_estimators", 200, 1500), learning_rate=t.suggest_float("learning_rate", .01, .2, log=True), max_depth=t.suggest_int("max_depth", 4, 14),
                              min_child_weight=t.suggest_float("min_child_weight", 1, 30, log=True), subsample=t.suggest_float("subsample", .5, 1), colsample_bytree=t.suggest_float("colsample_bytree", .1, 1), reg_lambda=t.suggest_float("reg_lambda", 1e-2, 30, log=True)),
    "CatBoost": lambda t: dict(iterations=t.suggest_int("iterations", 300, 1200), learning_rate=t.suggest_float("learning_rate", .02, .2, log=True), depth=t.suggest_int("depth", 5, 10),
                               l2_leaf_reg=t.suggest_float("l2_leaf_reg", .5, 20, log=True), random_strength=t.suggest_float("random_strength", .1, 5, log=True)),
    "RandomForest": lambda t: dict(n_estimators=200, max_features=t.suggest_float("max_features", .05, 1), min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 8), max_samples=t.suggest_float("max_samples", .4, 1)),
    "ExtraTrees": lambda t: dict(n_estimators=200, max_features=t.suggest_float("max_features", .05, 1), min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 8), min_samples_split=t.suggest_int("min_samples_split", 2, 12)),
    "MLP": lambda t: dict(width=t.suggest_categorical("width", [256, 512, 1024]), blocks=t.suggest_int("blocks", 1, 5), drop=t.suggest_float("drop", 0, .4), lr=t.suggest_float("lr", 2e-4, 5e-3, log=True),
                          wd=t.suggest_float("wd", 1e-6, 1e-1, log=True), epochs=t.suggest_int("epochs", 40, 160), bs=t.suggest_categorical("bs", [256, 512, 1024])),
}
DEF = {"LightGBM": dict(n_estimators=600, learning_rate=.05, num_leaves=63, min_child_samples=10, subsample=.8, colsample_bytree=.5, reg_lambda=1e-3),
       "XGBoost": dict(n_estimators=600, learning_rate=.05, max_depth=8, min_child_weight=1., subsample=.8, colsample_bytree=.5, reg_lambda=1.),
       "CatBoost": dict(iterations=1200, learning_rate=.05, depth=8, l2_leaf_reg=3., random_strength=1.),
       "RandomForest": dict(max_features=.33, min_samples_leaf=1, max_samples=1.), "ExtraTrees": dict(max_features=.33, min_samples_leaf=1, min_samples_split=2),
       "MLP": dict(width=512, blocks=3, drop=.1, lr=1e-3, wd=1e-4, epochs=80, bs=512)}
for m in sys.argv[1:]:
    for sd in SEEDS:
        for f, (a, b) in enumerate(gsplit(sd)):
            fn = f"{O}{m}_{sd}_{f}.npz"
            if os.path.exists(fn): continue
            t0 = time.time(); inner = list(GroupKFold(3, shuffle=True, random_state=sd).split(X[a], y[a], g[a]))

            def obj(t):
                k = SP[m](t)
                return float(np.sqrt(np.mean([np.mean((MODELS[m](seed=sd, **k).fit(X[a][p], y[a][p]).predict(X[a][q]) - y[a][q]) ** 2) for p, q in inner])))
            st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=sd * 10 + f)); st.enqueue_trial(DEF[m]); st.optimize(obj, n_trials=TR)
            best = SP[m](optuna.trial.FixedTrial(st.best_params)); t1 = time.time()
            if m in ("RandomForest", "ExtraTrees"): best["n_estimators"] = 400
            mo = MODELS[m](seed=sd, **best).fit(X[a], y[a]); t2 = time.time(); p = mo.predict(X[b]); t3 = time.time()
            p0 = MODELS[m](seed=sd).fit(X[a], y[a]).predict(X[b])
            np.savez(fn + ".tmp.npz", idx=b, p=p, p0=p0, best=json.dumps(best), inner_best=st.best_value, inner_default=st.trials[0].value, t_tune=t1 - t0, t_fit=t2 - t1, t_pred=t3 - t2)
            os.replace(fn + ".tmp.npz", fn); print(m, sd, f, "ayarli %.3f varsayilan %.3f  ic %.3f/%.3f  %.0fs" % (rmse(p, y[b]), rmse(p0, y[b]), st.best_value, st.trials[0].value, time.time() - t0), flush=True)
