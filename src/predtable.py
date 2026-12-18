"""
One long prediction table for every model, fold, lead and seed.

Each run writes one file under preds/<resolution>/<fold>/. Scoring reads only
these files and re-attaches the observed values from the data file by
timestamp, so no model output can carry its own (possibly shifted) truth.
"""
import numpy as np
import pandas as pd

import config as C

COLUMNS = ["resolution", "fold", "split", "model", "variant", "seed", "lead",
           "issue_time", "target_time", "y_true", "y_pred"]
QUANTILE_COLS = [f"q{int(round(q * 100)):02d}" for q in C.TFT_QUANTILES]


def write(df, resolution, fold, model, variant, seed, tag=""):
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"prediction table missing {missing}")
    extra = [c for c in QUANTILE_COLS if c in df.columns]
    out = df[COLUMNS + extra].copy()
    for c in ["issue_time", "target_time"]:
        out[c] = pd.to_datetime(out[c], utc=True)
    lead_steps = (out["target_time"] - out["issue_time"]) / \
        (pd.Timedelta(hours=1) if resolution == "hourly" else pd.Timedelta(days=1))
    if not np.allclose(lead_steps.to_numpy(dtype=float), out["lead"].to_numpy(dtype=float)):
        raise ValueError("lead does not equal target_time - issue_time")
    if out.duplicated(["split", "lead", "target_time"]).any():
        raise ValueError("duplicate (split, lead, target_time) rows")
    d = C.PRED_DIR / resolution / fold
    d.mkdir(parents=True, exist_ok=True)
    name = f"{model}__{variant}__seed{seed}{('__' + tag) if tag else ''}.csv.gz"
    out.to_csv(d / name, index=False)
    return d / name


def frame(meta, y_pred, resolution, fold, model, variant, seed, lead, quantiles=None):
    """Build a prediction frame from sample metadata."""
    df = pd.DataFrame({
        "resolution": resolution, "fold": fold, "split": meta["split"].to_numpy(),
        "model": model, "variant": variant, "seed": seed, "lead": lead,
        "issue_time": meta["issue_time"].to_numpy(),
        "target_time": meta["target_time"].to_numpy(),
        "y_true": meta["y"].to_numpy(), "y_pred": np.asarray(y_pred, dtype=float),
    })
    if quantiles is not None:
        for j, c in enumerate(QUANTILE_COLS):
            df[c] = quantiles[:, j]
    return df


def load(resolution, fold=None, models=None, variants=None):
    base = C.PRED_DIR / resolution
    files = sorted(base.glob(f"{fold or '*'}/*.csv.gz"))
    parts = []
    for f in files:
        model, variant = f.name.split("__")[:2]
        if models and model not in models:
            continue
        if variants and variant not in variants:
            continue
        parts.append(pd.read_csv(f, parse_dates=["issue_time", "target_time"]))
    if not parts:
        raise FileNotFoundError(f"no predictions under {base}")
    df = pd.concat(parts, ignore_index=True)
    for c in ["issue_time", "target_time"]:
        if df[c].dt.tz is None:
            df[c] = df[c].dt.tz_localize("UTC")
    return df
