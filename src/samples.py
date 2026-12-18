"""
Forecast samples on one continuous time axis.

A sample is (issue time t, lead k): inputs are known at t, the target is the
observed value at t + k. Samples are assigned to splits by TARGET year, and
inputs may come from the previous year (they are past observations), so every
model forecasts the same test targets.
"""
import numpy as np
import pandas as pd

import config as C


def step_of(resolution):
    return pd.Timedelta(hours=1) if resolution == "hourly" else pd.Timedelta(days=1)


def fold_years(fold):
    """Return (train_years, val_year or None, test_year) for a fold name."""
    if fold in C.FOLDS:
        f = C.FOLDS[fold]
        return list(f["train"]), f["val"], f["test"]
    if fold.startswith("cv"):
        test = int(fold[2:])
        return [y for y in C.CV_YEARS if y != test] + list(C.CV_EXTRA_TRAIN_YEARS), None, test
    raise KeyError(fold)


def assign_split(issue_time, target_time, fold, lookback_steps, resolution):
    """Label each sample train/val/test/None by target year.

    Training and validation samples are dropped when their input window
    [issue - lookback, issue] or target falls in the test year (purge), so no
    test-year value is ever used to fit a model."""
    train, val, test = fold_years(fold)
    ty = target_time.year
    split = np.full(len(target_time), None, dtype=object)
    split[np.isin(ty, train)] = "train"
    if val is not None:
        split[ty == val] = "val"
    split[ty == test] = "test"

    t0 = pd.Timestamp(f"{test}-01-01", tz="UTC")
    t1 = pd.Timestamp(f"{test + 1}-01-01", tz="UTC")
    win_start = issue_time - lookback_steps * step_of(resolution)
    # span [win_start, target_time] overlaps the test year [t0, t1)
    touches = (win_start < t1) & (target_time >= t0)
    fit = np.isin(split, ["train", "val"])
    split[fit & np.asarray(touches)] = None
    return split


def add_lag_features(df, cols, lags, rolls):
    """Lagged copies and trailing means (only past values)."""
    out = {}
    for c in cols:
        for k in lags:
            out[f"{c}_lag{k}"] = df[c].shift(k)
        for w in rolls:
            out[f"{c}_mean{w}"] = df[c].rolling(w, min_periods=w).mean()
    return pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)


def direct_samples(df, features, lead, fold, resolution, lookback_steps=0,
                   target_known=None):
    """Tabular direct-lead samples.

    features      columns taken at issue time
    target_known  columns taken at target time (known in advance, e.g. season)
    Returns a DataFrame with issue_time, target_time, split, y, target_filled,
    do_issue and the feature columns."""
    n = len(df)
    issue_pos = np.arange(n - lead)
    tgt_pos = issue_pos + lead
    out = pd.DataFrame({
        "issue_time": df.index[issue_pos],
        "target_time": df.index[tgt_pos],
        "y": df[C.TARGET].to_numpy()[tgt_pos],
        "target_filled": df["target_filled"].to_numpy()[tgt_pos].astype(bool),
        "do_issue": df[C.TARGET].to_numpy()[issue_pos],
    })
    X = df[features].to_numpy()[issue_pos]
    for j, c in enumerate(features):
        out[c] = X[:, j]
    for c in (target_known or []):
        out[f"{c}_target"] = df[c].to_numpy()[tgt_pos]
    out["split"] = assign_split(pd.DatetimeIndex(out["issue_time"]),
                                pd.DatetimeIndex(out["target_time"]),
                                fold, lookback_steps, resolution)
    feat_cols = list(features) + [f"{c}_target" for c in (target_known or [])]
    out = out.dropna(subset=feat_cols + ["y"])
    return out[out["split"].notna()].reset_index(drop=True), feat_cols


def windows(df, features, lookback, lead, fold, resolution):
    """Sequence windows for TST: X[t-L+1..t] -> y[t+lead]."""
    vals = df[features].to_numpy(dtype=np.float32)
    y_all = df[C.TARGET].to_numpy(dtype=np.float32)
    n = len(df)
    issue_pos = np.arange(lookback - 1, n - lead)
    tgt_pos = issue_pos + lead
    issue_time = df.index[issue_pos]
    target_time = df.index[tgt_pos]
    split = assign_split(issue_time, target_time, fold, lookback, resolution)
    keep = pd.notna(split)
    issue_pos, tgt_pos, split = issue_pos[keep], tgt_pos[keep], split[keep]
    idx = issue_pos[:, None] + np.arange(-lookback + 1, 1)[None, :]
    X = vals[idx].transpose(0, 2, 1)          # (N, n_features, L)
    meta = pd.DataFrame({
        "issue_time": df.index[issue_pos],
        "target_time": df.index[tgt_pos],
        "y": y_all[tgt_pos],
        "target_filled": df["target_filled"].to_numpy()[tgt_pos].astype(bool),
        "do_issue": y_all[issue_pos],
        "split": split,
    })
    ok = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(meta["y"].to_numpy())
    return X[ok], meta[ok].reset_index(drop=True)


def scaler_fit(train_df, cols):
    mu = train_df[cols].mean()
    sd = train_df[cols].std(ddof=0).replace(0, 1.0)
    return mu, sd
