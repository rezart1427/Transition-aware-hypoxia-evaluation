"""
Reference forecasts: persistence, climatology, Ridge AR.

Climatology is the mean target for each day of year over the training years
(filled targets excluded). It can be smoothed with a centred circular window
chosen on the validation year (config.CLIM_WINDOWS); the configured window is
1 day, i.e. no smoothing.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from . import samples as S


def doy365(t):
    """Day of year on a 365-day calendar (29 Feb maps to 28 Feb)."""
    t = pd.DatetimeIndex(t)
    d = t.dayofyear.to_numpy().copy()
    leap_after_feb = t.is_leap_year & (d >= 60)
    d[leap_after_feb] -= 1
    return d


def fit_climatology(df, years, window):
    """Daily climatology (365 values) of the target from the given years."""
    m = df.index.year.isin(years) & ~df["target_filled"].to_numpy()
    s = df.loc[m, C.TARGET]
    daily = s.groupby(doy365(s.index)).mean().reindex(np.arange(1, 366))
    daily = daily.interpolate(limit_direction="both")
    if window > 1:
        ext = np.concatenate([daily.values[-window:], daily.values, daily.values[:window]])
        sm = pd.Series(ext).rolling(window, center=True, min_periods=1).mean().values
        daily = pd.Series(sm[window:-window], index=daily.index)
    return daily


def clim_at(clim, times, resolution):
    """Evaluate the climatology at timestamps (hourly: linear within the day)."""
    t = pd.DatetimeIndex(times)
    d = doy365(t)
    v = clim.reindex(d).to_numpy()
    if resolution == "hourly":
        nxt = clim.reindex(np.where(d == 365, 1, d + 1)).to_numpy()
        frac = (t.hour.to_numpy() + t.minute.to_numpy() / 60.0) / 24.0
        v = v + (nxt - v) * frac
    return v


def choose_clim_window(df, fold, resolution):
    train, val, _ = S.fold_years(fold)
    if val is None:
        return None
    m = (df.index.year == val) & ~df["target_filled"].to_numpy()
    y = df.loc[m, C.TARGET].to_numpy()
    scores = {}
    for w in C.CLIM_WINDOWS:
        c = fit_climatology(df, train, w)
        p = clim_at(c, df.index[m], resolution)
        scores[w] = float(np.sqrt(np.mean((y - p) ** 2)))
    return min(scores, key=scores.get), scores


def run_reference(df, resolution, fold, lead, clim_window):
    """Persistence and climatology forecasts for one lead."""
    train, _, _ = S.fold_years(fold)
    smp, _ = S.direct_samples(df, [C.TARGET], lead, fold, resolution)
    clim = fit_climatology(df, train, clim_window)
    out = {
        "persistence": smp["do_issue"].to_numpy(),
        "climatology": clim_at(clim, smp["target_time"], resolution),
    }
    info = {"lead": lead, "clim_window": clim_window}
    return smp, out, info


# ------------------------------------------------------------------
# Ridge AR: lagged DO plus annual harmonics at issue and target time
# ------------------------------------------------------------------
def ridge_features(df, resolution):
    lags = C.RIDGE_LAGS[resolution]
    d = pd.DataFrame(index=df.index)
    for k in lags:
        d[f"DO_lag{k}"] = df[C.TARGET].shift(k)
    d["Julian_Sin"] = df["Julian_Sin"]
    d["Julian_Cos"] = df["Julian_Cos"]
    d[C.TARGET] = df[C.TARGET]
    d["target_filled"] = df["target_filled"]
    feats = [f"DO_lag{k}" for k in lags] + ["Julian_Sin", "Julian_Cos"]
    return d, feats, max(lags)


def run_ridge(df, resolution, fold, lead, alpha=None):
    d, feats, maxlag = ridge_features(df, resolution)
    smp, cols = S.direct_samples(d, feats, lead, fold, resolution,
                                 lookback_steps=maxlag,
                                 target_known=["Julian_Sin", "Julian_Cos"])
    tr = (smp["split"] == "train") & ~smp["target_filled"]
    va = (smp["split"] == "val") & ~smp["target_filled"]

    def make(a):
        return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=a))])

    tuning = []
    if alpha is None:
        best = (np.inf, None)
        for a in C.RIDGE_ALPHAS:
            m = make(a).fit(smp.loc[tr, cols], smp.loc[tr, "y"])
            r = float(np.sqrt(np.mean((m.predict(smp.loc[va, cols]) - smp.loc[va, "y"]) ** 2)))
            tuning.append({"alpha": a, "val_rmse": r})
            if r < best[0]:
                best = (r, a)
        alpha = best[1]
    model = make(alpha).fit(smp.loc[tr, cols], smp.loc[tr, "y"])
    pred = model.predict(smp[cols])
    coefs = pd.Series(model.named_steps["ridge"].coef_, index=cols)
    return smp, pred, {"lead": lead, "alpha": alpha, "tuning": tuning,
                       "coef_std": coefs.to_dict()}
