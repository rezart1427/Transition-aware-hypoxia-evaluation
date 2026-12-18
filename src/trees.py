"""
Random forest and XGBoost on issue-time predictors (direct forecast per lead).

Variants (config.FEATURES): "all", "memory_season", "no_river", ...; add the
suffix "+lags" to include lagged values and trailing means of every input.
Targets that were filled from climatology are left out of fitting and
validation.
"""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

import config as C
from . import samples as S


def full_grid(d):
    keys = list(d)
    return [dict(zip(keys, v)) for v in product(*d.values())]


def grid(d):
    """Settings tried in tuning: config.TREE_N_SETTINGS drawn at random (seed
    config.TREE_SEARCH_SEED) from the full grid, the same budget as the TST/TFT
    random search (40 settings). The same draw is
    used for every lead, fold and variant."""
    full = full_grid(d)
    n = C.TREE_N_SETTINGS
    if n is None or len(full) <= n:
        return full
    pick = np.sort(np.random.default_rng(C.TREE_SEARCH_SEED).choice(len(full), n, replace=False))
    return [full[i] for i in pick]


def prepare(df, resolution, variant, lead, fold):
    """variant = base[+lags][+known]. "+known" adds the known-future inputs
    (config.KNOWN_FUTURE) at the target time, the information TFT gets
    through its decoder."""
    base, *mods = variant.split("+")
    lagged = "lags" if "lags" in mods else ""
    known = list(C.KNOWN_FUTURE[resolution]) if "known" in mods else None
    feats = list(C.FEATURES[resolution][base])
    lookback = 0
    work = df
    if lagged == "lags":
        lags, rolls = C.TREE_LAGS[resolution], C.TREE_ROLL[resolution]
        work = S.add_lag_features(df, feats, lags, rolls)
        extra = [f"{c}_lag{k}" for c in feats for k in lags] + \
                [f"{c}_mean{w}" for c in feats for w in rolls]
        feats = feats + extra
        lookback = max(lags + rolls)
    smp, cols = S.direct_samples(work, feats, lead, fold, resolution,
                                 lookback_steps=lookback, target_known=known)
    return smp, cols


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def make_model(kind, params, resolution, seed):
    if kind == "rf":
        return RandomForestRegressor(bootstrap=True, random_state=seed, n_jobs=-1,
                                     **params)
    p = dict(params)
    n_est = p.pop("n_estimators", C.XGB_N_ESTIMATORS)
    return XGBRegressor(objective="reg:squarederror", tree_method="hist",
                        random_state=seed, n_jobs=C.XGB_N_JOBS, n_estimators=n_est, **p)


def tune(kind, smp, cols, resolution, seed=0):
    tr = (smp["split"] == "train") & ~smp["target_filled"]
    va = (smp["split"] == "val") & ~smp["target_filled"]
    Xtr, ytr = smp.loc[tr, cols].to_numpy(np.float32), smp.loc[tr, "y"].to_numpy(np.float32)
    Xva, yva = smp.loc[va, cols].to_numpy(np.float32), smp.loc[va, "y"].to_numpy(np.float32)
    rows, best = [], (np.inf, None)
    space = grid(C.RF_GRID[resolution]) if kind == "rf" else grid(C.XGB_GRID)
    for params in space:
        if kind == "rf":
            m = make_model("rf", params, resolution, seed).fit(Xtr, ytr)
            used = dict(params)
        else:
            m = XGBRegressor(objective="reg:squarederror", tree_method="hist",
                             random_state=seed, n_jobs=C.XGB_N_JOBS,
                             n_estimators=C.XGB_N_ESTIMATORS,
                             early_stopping_rounds=C.XGB_EARLY_STOP, **params)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            used = dict(params, n_estimators=int(m.best_iteration) + 1)
        r = _rmse(m.predict(Xva), yva)
        rows.append({**used, "val_rmse": r})
        if r < best[0]:
            best = (r, used)
    return best[1], pd.DataFrame(rows).sort_values("val_rmse")


def fit_predict(kind, smp, cols, params, resolution, seed=0):
    """Fit on the training split with fixed parameters; predict every row."""
    tr = (smp["split"] == "train") & ~smp["target_filled"]
    m = make_model(kind, params, resolution, seed)
    m.fit(smp.loc[tr, cols].to_numpy(np.float32), smp.loc[tr, "y"].to_numpy(np.float32))
    return m, m.predict(smp[cols].to_numpy(np.float32))


def grouped_permutation_importance(model, smp, cols, groups, split="test",
                                   n_repeats=20, seed=0, block=None):
    """Increase in RMSE when a whole group of predictors is permuted together.

    With block (steps), rows are permuted in contiguous blocks, which keeps
    within-block autocorrelation of the permuted predictors."""
    rng = np.random.default_rng(seed)
    m = (smp["split"] == split) & ~smp["target_filled"]
    X = smp.loc[m, cols].to_numpy(np.float32)
    y = smp.loc[m, "y"].to_numpy(np.float32)
    base = _rmse(model.predict(X), y)
    out = []
    n = len(X)
    for g, members in groups.items():
        root = lambda c: c.split("_lag")[0].split("_mean")[0].replace("_target", "")
        j = [cols.index(c) for c in cols if c in members or root(c) in members]
        if not j:
            continue
        inc = []
        for _ in range(n_repeats):
            Xp = X.copy()
            if block:
                starts = np.arange(0, n, block)
                order = rng.permutation(len(starts))
                perm = np.concatenate([np.arange(starts[k], min(starts[k] + block, n))
                                       for k in order])
            else:
                perm = rng.permutation(n)
            Xp[:, j] = X[perm][:, j]
            inc.append(_rmse(model.predict(Xp), y) - base)
        out.append({"group": g, "members": ",".join(cols[k] for k in j),
                    "rmse_increase_mean": float(np.mean(inc)),
                    "rmse_increase_sd": float(np.std(inc)), "base_rmse": base})
    return pd.DataFrame(out).sort_values("rmse_increase_mean", ascending=False)


PREDICTOR_GROUPS = {
    "hourly": {"memory": ["DO_B"], "stratification": ["T_S", "rho_S", "DT", "Drho"],
               "wind": ["u_wind", "v_wind"],
               "tide": ["tide", "tide_m2amp", "tide_m2sin", "tide_m2cos", "tide_local"],
               "river": ["Conn_R"],
               "season": ["Julian_Sin", "Julian_Cos"]},
    "daily": {"memory": ["DO_B"], "stratification": ["T_S", "rho_S", "DT", "Drho"],
              "wind": ["u_wind_dmean", "v_wind_dmean", "u_wind", "v_wind"],
              "tide": ["tide_range", "tide_m2amp", "tide_m2sin", "tide_m2cos",
                       "tide_local_range"],
              "river": ["Conn_R_dmean", "Conn_R"],
              "season": ["Julian_Sin", "Julian_Cos"]},
}
