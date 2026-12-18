"""
All verification from the prediction table.

Rules enforced here:
- Observed target and issue-time DO come from the data file, joined by
  timestamp; a model's own y_true must agree or scoring stops.
- Models are compared on one common set of target times (per resolution,
  fold, split and lead). Targets filled from climatology are excluded.
- Intervals use a circular moving-block bootstrap with block length
  max(lead, MIN_BLOCK), paired across models.
"""
import numpy as np
import pandas as pd
from scipy import stats

import config as C


# ------------------------------------------------------------------
# Preparation
# ------------------------------------------------------------------
def attach_truth(pred, df):
    y = df[C.TARGET]
    p = pred.copy()
    p["y_obs"] = y.reindex(pd.DatetimeIndex(p["target_time"])).to_numpy()
    p["do_issue"] = y.reindex(pd.DatetimeIndex(p["issue_time"])).to_numpy()
    p["target_filled"] = df["target_filled"].reindex(
        pd.DatetimeIndex(p["target_time"])).to_numpy().astype(bool)
    diff = np.abs(p["y_obs"] - p["y_true"])
    if (diff > 1e-3).any():
        bad = p.loc[diff > 1e-3, ["model", "variant", "lead", "target_time"]].head()
        raise ValueError(f"y_true disagrees with the data file:\n{bad}")
    p["key"] = p["model"] + ":" + p["variant"]
    return p


def add_seed_ensembles(p):
    """Mean over seeds as an extra member with seed = -1."""
    multi = p.groupby("key")["seed"].nunique()
    keys = multi[multi > 1].index
    if not len(keys):
        return p
    q = p[p["key"].isin(keys)]
    cols = ["resolution", "fold", "split", "model", "variant", "lead", "issue_time",
            "target_time", "key"]
    ens = q.groupby(cols, as_index=False).agg(
        y_pred=("y_pred", "mean"), y_true=("y_true", "first"), y_obs=("y_obs", "first"),
        do_issue=("do_issue", "first"), target_filled=("target_filled", "first"),
        n_seeds=("seed", "nunique"))
    ens["seed"] = -1
    return pd.concat([p, ens], ignore_index=True)


def common_set(p, keys, split="test"):
    """Rows of the given split, restricted to target times every key covers
    (seed -1 or 0 used for neural keys), excluding filled targets."""
    q = p[(p["split"] == split) & p["key"].isin(keys) & ~p["target_filled"]]
    # neural models: use the seed ensemble (-1) where it exists
    has_ens = set(q.loc[q["seed"] == -1, "key"])
    q = q[(q["seed"] == -1) | ~q["key"].isin(has_ens)]
    wide = q.pivot_table(index=["lead", "target_time"], columns="key", values="y_pred")
    # per lead: keep target times covered by every model that has that lead
    parts = []
    for _, g in wide.groupby(level=0):
        avail = [k for k in g.columns if g[k].notna().any()]
        parts.append(g.dropna(subset=avail))
    wide = pd.concat(parts)
    first = q.drop_duplicates(["lead", "target_time"]).set_index(["lead", "target_time"])
    wide["y_obs"] = first["y_obs"].reindex(wide.index).to_numpy()
    wide["do_issue"] = first["do_issue"].reindex(wide.index).to_numpy()
    return wide.reset_index()


def keys_at(wide, keys, lead):
    w = wide[wide["lead"] == lead]
    return [k for k in keys if k in w.columns and len(w) and w[k].notna().all()]


# ------------------------------------------------------------------
# Basic scores
# ------------------------------------------------------------------
def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def continuous(y, p):
    y, p = np.asarray(y), np.asarray(p)
    e = p - y
    ss = np.sum((y - y.mean()) ** 2)
    return {"n": len(y), "RMSE": rmse(y, p), "MAE": float(np.mean(np.abs(e))),
            "bias": float(np.mean(e)),
            "R2": float(1 - np.sum(e ** 2) / ss) if ss > 0 else np.nan}


def block_indices(n, block, n_boot, rng):
    """Circular moving-block bootstrap index arrays, shape (n_boot, n)."""
    block = int(min(max(block, 1), n))
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(n_boot, -1)[:, :n]


def boot_rmse(y, preds, block, n_boot=None, seed=None, extra=False):
    """Bootstrap RMSE for several aligned forecasts (dict name -> array).
    Returns dict name -> array of n_boot RMSEs (same resamples for all).
    extra=True: also returns the MAE and R2 of the same resamples
    (RMSE dict, MAE dict, R2 dict)."""
    n_boot = n_boot or C.N_BOOT
    rng = np.random.default_rng(C.BOOT_SEED if seed is None else seed)
    y = np.asarray(y)
    out = {k: np.empty(n_boot) for k in preds}
    mae = {k: np.empty(n_boot) for k in preds}
    r2 = {k: np.empty(n_boot) for k in preds}
    chunk = max(1, int(2e7 // max(len(y), 1)))
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        idx = block_indices(len(y), block, m, rng)
        if extra:
            yb = y[idx]
            ss = ((yb - yb.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        for k, p in preds.items():
            e = np.asarray(p) - y
            e2 = e ** 2
            out[k][s:s + m] = np.sqrt(e2[idx].mean(axis=1))
            if extra:
                mae[k][s:s + m] = np.abs(e)[idx].mean(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    r2[k][s:s + m] = np.where(ss > 0, 1 - e2[idx].sum(axis=1) / ss, np.nan)
    return (out, mae, r2) if extra else out


def dm_test(y, p1, p2, lead):
    """Diebold-Mariano test on squared errors, Newey-West variance with
    lag lead-1 and the Harvey-Leybourne-Newbold correction. Positive
    statistic: p1 has larger error than p2."""
    d = (np.asarray(p1) - y) ** 2 - (np.asarray(p2) - y) ** 2
    n = len(d)
    h = max(int(lead), 1)
    dc = d - d.mean()
    gamma = [np.dot(dc[k:], dc[:n - k]) / n for k in range(h)]
    var = gamma[0] + 2 * sum((1 - k / h) * gamma[k] for k in range(1, h))
    if var <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var / n)
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * k
    pval = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(pval)


def months(times):
    return pd.DatetimeIndex(times).month


# ------------------------------------------------------------------
# Continuous scores with intervals and paired tests
# ------------------------------------------------------------------
REFS = ["persistence:ref", "climatology:ref"]


def continuous_table(wide, keys, resolution, lead, period="Full"):
    w = wide[(wide["lead"] == lead) & months(wide["target_time"]).isin(C.PERIODS[period])]
    w = w.sort_values("target_time")
    y = w["y_obs"].to_numpy()
    block = max(lead, C.MIN_BLOCK[resolution])
    preds = {k: w[k].to_numpy() for k in keys}
    boots, bmae, br2 = boot_rmse(y, preds, block, extra=True)
    rows = []
    for k in keys:
        r = {"lead": lead, "period": period, "key": k, **continuous(y, preds[k])}
        b = boots[k]
        r["RMSE_lo"], r["RMSE_hi"] = np.percentile(b, [2.5, 97.5])
        # same resamples: intervals for all continuous scores
        r["MAE_lo"], r["MAE_hi"] = np.percentile(bmae[k], [2.5, 97.5])
        r["R2_lo"], r["R2_hi"] = np.nanpercentile(br2[k], [2.5, 97.5])
        for ref in REFS:
            if ref not in preds or ref == k:
                continue
            tag = ref.split(":")[0]
            sk = 1 - b / boots[ref]
            r[f"skill_{tag}"] = 1 - r["RMSE"] / rmse(y, preds[ref])
            r[f"skill_{tag}_lo"], r[f"skill_{tag}_hi"] = np.percentile(sk, [2.5, 97.5])
            r[f"dm_{tag}_stat"], r[f"dm_{tag}_p"] = dm_test(y, preds[k], preds[ref], lead)
        rows.append(r)
    return pd.DataFrame(rows)


def pairwise_table(wide, keys, resolution, lead, period="Full"):
    """RMSE difference (row minus column) with paired bootstrap CI and DM p."""
    w = wide[(wide["lead"] == lead) & months(wide["target_time"]).isin(C.PERIODS[period])]
    w = w.sort_values("target_time")
    y = w["y_obs"].to_numpy()
    block = max(lead, C.MIN_BLOCK[resolution])
    preds = {k: w[k].to_numpy() for k in keys}
    boots = boot_rmse(y, preds, block)
    rows = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            d = boots[a] - boots[b]
            stat, p = dm_test(y, preds[a], preds[b], lead)
            rows.append({"lead": lead, "period": period, "a": a, "b": b,
                         "rmse_a_minus_b": rmse(y, preds[a]) - rmse(y, preds[b]),
                         "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                         "dm_stat": stat, "dm_p": p})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Events (DO below threshold)
# ------------------------------------------------------------------
def contingency(obs, fc):
    obs, fc = np.asarray(obs, bool), np.asarray(fc, bool)
    tp = int(np.sum(obs & fc)); fp = int(np.sum(~obs & fc))
    fn = int(np.sum(obs & ~fc)); tn = int(np.sum(~obs & ~fc))
    n = tp + fp + fn + tn
    pod = tp / (tp + fn) if tp + fn else np.nan
    pofd = fp / (fp + tn) if fp + tn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    exp = ((tp + fn) * (tp + fp) + (tn + fn) * (tn + fp)) / n if n else np.nan
    hss = (tp + tn - exp) / (n - exp) if n and n != exp else np.nan
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "POD_recall": pod, "precision": prec, "POFD": pofd,
            "freq_bias": (tp + fp) / (tp + fn) if tp + fn else np.nan,
            "F1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
            "balanced_acc": (pod + 1 - pofd) / 2 if np.isfinite(pod) and np.isfinite(pofd) else np.nan,
            "peirce": pod - pofd if np.isfinite(pod) and np.isfinite(pofd) else np.nan,
            "heidke": hss}


def event_table(wide, keys, lead, period="JAS"):
    w = wide[(wide["lead"] == lead) & months(wide["target_time"]).isin(C.PERIODS[period])]
    rows = []
    for thr in C.THRESHOLDS:
        obs = w["y_obs"].to_numpy() < thr
        for k in keys:
            rows.append({"lead": lead, "period": period, "threshold": thr, "key": k,
                         "n": len(w), **contingency(obs, w[k].to_numpy() < thr)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Transitions: conditional on the observed state at issue time
# ------------------------------------------------------------------
def transition_class(do_issue, do_target, thr):
    a, b = np.asarray(do_issue) < thr, np.asarray(do_target) < thr
    return np.select([~a & ~b, ~a & b, a & b, a & ~b],
                     ["Oxygenated", "Onset", "Persistent hypoxia", "Reoxygenation"],
                     default="")


def transition_table(wide, keys, lead, thr=None):
    """Two binary problems. Issue oxygenated: event = onset. Issue hypoxic:
    event = reoxygenation. Class recall alone rewards bias, so precision,
    frequency bias, Peirce and Heidke are reported as well."""
    thr = thr or C.TRANSITION_THRESHOLD
    w = wide[wide["lead"] == lead]
    hyp_issue = w["do_issue"].to_numpy() < thr
    obs_target_hyp = w["y_obs"].to_numpy() < thr
    rows = []
    for k in keys:
        fc_hyp = w[k].to_numpy() < thr
        for name, sel, obs_ev, fc_ev in [
            ("onset | oxygenated issue", ~hyp_issue, obs_target_hyp, fc_hyp),
            ("reoxygenation | hypoxic issue", hyp_issue, ~obs_target_hyp, ~fc_hyp),
        ]:
            ct = contingency(obs_ev[sel], fc_ev[sel])
            rows.append({"lead": lead, "key": k, "problem": name,
                         "n_issue_state": int(sel.sum()), **ct})
    return pd.DataFrame(rows)


def transition_recall(wide, keys, lead, thr=None):
    """Per observed class: n and fraction with the correct target state
    (recall of each transition class)."""
    thr = thr or C.TRANSITION_THRESHOLD
    w = wide[wide["lead"] == lead]
    cls = transition_class(w["do_issue"], w["y_obs"], thr)
    obs_t = w["y_obs"].to_numpy() < thr
    rows = []
    for k in keys:
        ok = (w[k].to_numpy() < thr) == obs_t
        for c in ["Oxygenated", "Onset", "Persistent hypoxia", "Reoxygenation"]:
            m = cls == c
            rows.append({"lead": lead, "key": k, "class": c, "n": int(m.sum()),
                         "correct": int(ok[m].sum()),
                         "recall": ok[m].mean() if m.any() else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Episodes
# ------------------------------------------------------------------
def _runs(v):
    """(start, stop) index pairs of the True runs of a boolean array."""
    out, i = [], 0
    while i < len(v):
        if v[i]:
            j = i
            while j < len(v) and v[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def on_grid(times, hyp, resolution):
    """Boolean hypoxic series on the full regular grid of the scored period.
    Steps without a scored value (buoy outages) are unknown, not oxygenated:
    an unknown stretch takes the state of the scored steps around it when both
    sides agree; otherwise it is set to 'not hypoxic' and stays marked unknown.
    Returns (grid, x, known)."""
    times = pd.DatetimeIndex(times)
    step = pd.Timedelta(hours=1) if resolution == "hourly" else pd.Timedelta(days=1)
    grid = pd.date_range(times.min(), times.max(), freq=step)
    s = pd.Series(np.asarray(hyp, float), index=times).reindex(grid)
    known = s.notna().to_numpy()
    f, b = s.ffill(), s.bfill()
    same = s.isna() & (f == b)
    s[same] = f[same]
    return grid, s.fillna(0.0).to_numpy().astype(bool), known


def episodes(times, hyp, resolution):
    """Hypoxic episodes from a boolean series.
    1. Outages are bridged as in on_grid.
    2. Oxygenated gaps shorter than MERGE_GAP steps between two hypoxic runs
       are merged.
    3. Merged runs shorter than MIN_RUN steps are dropped.
    Returns a list of (onset_time, end_time, onset_uncertain, end_uncertain);
    end = first oxygenated step. A boundary is uncertain when the step next to
    it has no scored value or is the edge of the scored period."""
    grid, x, known = on_grid(times, hyp, resolution)
    step = pd.Timedelta(hours=1) if resolution == "hourly" else pd.Timedelta(days=1)
    gap = C.EPISODE_MERGE_GAP[resolution]
    minrun = C.EPISODE_MIN_RUN[resolution]
    r = _runs(x)
    for (a0, a1), (b0, b1) in zip(r[:-1], r[1:]):
        if b0 - a1 < gap:
            x[a1:b0] = True
    eps = []
    for a, b in _runs(x):
        if b - a < minrun:
            continue
        on_unc = bool(a == 0 or not known[a - 1])
        end_unc = bool(b >= len(grid) or not known[b])
        eps.append((grid[a], grid[b] if b < len(grid) else grid[-1] + step, on_unc, end_unc))
    return eps


def match_events(obs_times, fc_times, window):
    """One-to-one matching of forecast to observed event times that keeps the
    time order. Among all order-keeping matchings it takes the one with the
    most pairs within +/- window, then the smallest total timing error.
    Returns (hits [(observed, forecast)], missed observed, false forecast)."""
    obs, fc = sorted(obs_times), sorted(fc_times)
    n, m = len(obs), len(fc)
    w = window.total_seconds()
    d = [[abs((f - o).total_seconds()) for f in fc] for o in obs]
    best = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]   # (pairs, -total error)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = max(best[i - 1][j], best[i][j - 1])
            if d[i - 1][j - 1] <= w:
                p, s = best[i - 1][j - 1]
                c = max(c, (p + 1, s - d[i - 1][j - 1]))
            best[i][j] = c
    hits, i, j = [], n, m
    while i > 0 and j > 0:
        p, s = best[i - 1][j - 1]
        if d[i - 1][j - 1] <= w and best[i][j] == (p + 1, s - d[i - 1][j - 1]):
            hits.append((obs[i - 1], fc[j - 1]))
            i, j = i - 1, j - 1
        elif best[i][j] == best[i - 1][j]:
            i -= 1
        else:
            j -= 1
    hits.reverse()
    ho, hf = {o for o, _ in hits}, {f for _, f in hits}
    return hits, [o for o in obs if o not in ho], [f for f in fc if f not in hf]


def episode_table(wide, keys, lead, resolution, thr=None):
    """Two kinds of result per forecast and event (onset, end).
    Episodes: observed and forecast boundaries matched in time order within
      the window; boundaries next to an outage are left out (n_uncertain).
    Season: first onset and last end of the scored year, timing error
      (forecast minus observed, in steps). First onset: the forecast onset
      that the matching pairs with the first observed onset (none: not
      available), and the warning time = lead minus timing error = time from
      the issue of that forecast to the observed onset (the first CORRECT
      onset warning). A forecast episode that the
      matching counts as a false onset gives no warning time. Last end:
      the last forecast end, without the matching window."""
    thr = thr or C.TRANSITION_THRESHOLD
    w = wide[wide["lead"] == lead].sort_values("target_time")
    t = w["target_time"]
    unit = pd.Timedelta(hours=1) if resolution == "hourly" else pd.Timedelta(days=1)
    window = C.EPISODE_MATCH_WINDOW[resolution] * unit
    obs_eps = episodes(t, w["y_obs"].to_numpy() < thr, resolution)
    rows = []
    for k in keys:
        fc_eps = episodes(t, w[k].to_numpy() < thr, resolution)
        for kind, j in [("onset", 0), ("end", 1)]:
            o = [e[j] for e in obs_eps if not e[2 + j]]
            f = [e[j] for e in fc_eps if not e[2 + j]]
            hits, miss, false = match_events(o, f, window)
            err = [(ft - ot) / unit for ot, ft in hits]
            last = 0 if kind == "onset" else -1
            so = obs_eps[last][j] if obs_eps and not obs_eps[last][2 + j] else pd.NaT
            sf = fc_eps[last][j] if fc_eps and not fc_eps[last][2 + j] else pd.NaT
            if kind == "onset":
                sf = dict(hits).get(so, pd.NaT) if pd.notna(so) else pd.NaT
            serr = (sf - so) / unit if pd.notna(so) and pd.notna(sf) else np.nan
            rows.append({"lead": lead, "key": k, "event": kind,
                         "n_observed": len(o), "n_uncertain": len(obs_eps) - len(o),
                         "n_forecast": len(f),
                         "hits": len(hits), "misses": len(miss), "false": len(false),
                         "timing_errors": ";".join(f"{e:+.0f}" for e in err),
                         "mean_abs_timing_error": float(np.mean(np.abs(err))) if err else np.nan,
                         "n_obs_episodes": len(obs_eps), "n_fc_episodes": len(fc_eps),
                         "season_observed": so, "season_forecast": sf,
                         "season_error": serr,
                         "warning_time": lead - serr if kind == "onset" else np.nan})
    obs_list = pd.DataFrame(obs_eps, columns=["onset", "end", "onset_uncertain", "end_uncertain"])
    return pd.DataFrame(rows), obs_list


# ------------------------------------------------------------------
# State-space maps with a null forecast of the same errors
# ------------------------------------------------------------------
def season_shift(times, e, lead, rng):
    """Errors of a null forecast: e circularly shifted in time inside each
    calendar quarter (Jan-Mar, Apr-Jun, Jul-Sep, Oct-Dec), by at least `lead`
    steps where the quarter is long enough. Keeps the size, autocorrelation
    and season of the errors and breaks their link to the oxygen state."""
    e = np.asarray(e, float)
    q = (np.asarray(months(times)) - 1) // 3
    out = np.empty(len(e))
    for k in np.unique(q):
        j = np.flatnonzero(q == k)
        n = len(j)
        if n < 2:
            out[j] = e[j]
            continue
        s = rng.integers(lead, n - lead) if n > 2 * lead else rng.integers(1, n)
        out[j] = np.roll(e[j], s)
    return out


def state_space(wide, key, lead, bins_do, bins_d, min_count, thr=None, reps=None,
                seed=0):
    """Target-state accuracy by (issue DO, observed change). The null forecast
    adds the model's own residuals, circularly shifted in time, to the
    observations: same error distribution and autocorrelation, but no link
    between errors and oxygen state."""
    thr = thr or C.TRANSITION_THRESHOLD
    reps = reps or C.STATE_SPACE_NULL_REPS
    w = wide[wide["lead"] == lead].sort_values("target_time")
    y, p, x0 = w["y_obs"].to_numpy(), w[key].to_numpy(), w["do_issue"].to_numpy()
    dlt = y - x0
    ix = np.digitize(x0, bins_do) - 1
    iy = np.digitize(dlt, bins_d) - 1
    ok_model = (p < thr) == (y < thr)
    res = p - y
    rng = np.random.default_rng(seed)
    n = len(y)
    null_acc = np.zeros((reps, n))
    for r in range(reps):
        null_acc[r] = ((y + season_shift(w["target_time"], res, lead, rng)) < thr) == (y < thr)
    rows = []
    for i in range(len(bins_do) - 1):
        for j in range(len(bins_d) - 1):
            m = (ix == i) & (iy == j)
            c = int(m.sum())
            if c < min_count:
                continue
            na = null_acc[:, m].mean(axis=1)
            rows.append({"do_lo": bins_do[i], "do_hi": bins_do[i + 1],
                         "d_lo": bins_d[j], "d_hi": bins_d[j + 1], "n": c,
                         "acc_model": ok_model[m].mean(), "acc_null": na.mean(),
                         "acc_null_lo": np.percentile(na, 2.5),
                         "acc_null_hi": np.percentile(na, 97.5)})
    overall = {"key": key, "lead": lead, "acc_model": ok_model.mean(),
               "acc_null": null_acc.mean(),
               "errors_model": int((~ok_model).sum()),
               "errors_null_mean": float((1 - null_acc).sum(axis=1).mean())}
    return pd.DataFrame(rows), overall


# ------------------------------------------------------------------
# Probabilities from validation residuals
# ------------------------------------------------------------------
def residual_probability(val_res, y_pred, thr):
    """P(DO < thr) = fraction of validation residuals r with y_pred + r < thr."""
    r = np.sort(np.asarray(val_res))
    return np.searchsorted(r, thr - np.asarray(y_pred), side="left") / len(r)


def auc(obs, prob):
    obs = np.asarray(obs, bool)
    if obs.all() or (~obs).all():
        return np.nan
    r = stats.rankdata(prob)
    n1 = obs.sum(); n0 = len(obs) - n1
    return float((r[obs].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def probability_scores(obs, prob, n_bins=10):
    """Brier score, ROC AUC and reliability-diagram bins."""
    obs = np.asarray(obs, float)
    bs = float(np.mean((prob - obs) ** 2))
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(prob, edges) - 1, 0, n_bins - 1)
    rel = [{"bin_lo": edges[i], "bin_hi": edges[i + 1], "n": int((b == i).sum()),
            "mean_prob": float(prob[b == i].mean()) if (b == i).any() else np.nan,
            "obs_freq": float(obs[b == i].mean()) if (b == i).any() else np.nan}
           for i in range(n_bins)]
    return {"brier": bs, "AUC": auc(obs.astype(bool), prob)}, pd.DataFrame(rel)
