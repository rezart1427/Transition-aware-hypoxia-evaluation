"""
Additional analyses computed from the saved data and predictions (no model is
fitted here). Output: results/analyses/.

  python analyses.py severity river vif tftimp logit onset seeds neff qc costloss

  severity  hypoxia severity by year 2019-2025
  river     DO-discharge cross-correlation, raw and with monthly means removed,
            r and 95% interval at the model lag
  vif       predictor correlation matrix and variance inflation factors
  tftimp    TFT variable weights over the 5 seeds, the relative time index, and
            agreement with the RF/XGBoost permutation importance
  logit     logistic model of a correct state forecast, model vs null forecast
  onset     P(onset) = P(DO < 3 at target | DO >= 3 at issue)
  seeds     does the seed spread exceed the differences between models
  neff      effective sample size per lead
  qc        values removed by the 99th-percentile change rule
  costloss  relative economic value for a cost-loss user
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import run_scoring as RS
from src import data as D
from src import predtable as P
from src import samples as S
from src import scoring as SC
from src import trees as T

OUT = C.RESULTS_DIR / "analyses"
FOLDS = ["main", "fwd2025"]
TEST_YEAR = {"main": 2024, "fwd2025": 2025}
MAIN_KEYS = ["persistence:ref", "climatology:ref", "ridge:memory",
             "rf:all", "xgb:all", "tst:all", "tft:all"]
LEARNED = ["ridge:memory", "rf:all", "xgb:all", "tst:all", "tft:all"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def save(t, name):
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"{name}.csv", index=False)
    return t


_cache = {}


def tables(res, fold):
    """Test and validation tables of the main models (seed means for TST/TFT)."""
    if (res, fold) not in _cache:
        df = D.load(res)
        p = P.load(res, fold=fold, models=["persistence", "climatology", "ridge", "rf",
                                          "xgb", "tst", "tft"],
                   variants=["ref", "memory", "all"])
        p = SC.add_seed_ensembles(SC.attach_truth(p, df))
        keys = [k for k in RS.ordered(p["key"].unique()) if k in MAIN_KEYS]
        _cache[(res, fold)] = (p, SC.common_set(p, keys, "test"),
                               SC.common_set(p, keys, "val"), keys)
    return _cache[(res, fold)]


def jas_probs(res, fold, L, thr, season=False):
    """P(DO < thr) on Jul-Sep test targets from validation residuals, exactly
    as in run_scoring (probability.csv). season=True: only the validation
    residuals of Jul-Sep targets (sensitivity analysis; the whole year is the
    main method)."""
    _, wide, vwide, keys = tables(res, fold)
    wt = wide[wide["lead"] == L]
    wt = wt[SC.months(wt["target_time"]).isin(C.PERIODS["JAS"])].sort_values("target_time")
    wv = vwide[vwide["lead"] == L]
    if season:
        wv = wv[SC.months(wv["target_time"]).isin(C.PERIODS["JAS"])]
    probs = {}
    for key in SC.keys_at(wide, keys, L):
        if key not in wv.columns or wv[key].isna().all():
            continue
        r = (wv["y_obs"] - wv[key]).dropna().to_numpy()
        probs[key] = SC.residual_probability(r, wt[key].to_numpy(), thr)
    return wt.reset_index(drop=True), probs


# ------------------------------------------------------------------
def severity():
    d, h = D.load("daily"), D.load("hourly")
    rows = []
    for y in range(2019, 2026):
        dd = d[(d.index.year == y) & ~d["target_filled"]]
        jas = dd[dd.index.month.isin([7, 8, 9])]
        hh = h[(h.index.year == y)]
        hj = hh[hh.index.month.isin([7, 8, 9])]
        obs_h = hj[~hj["target_filled"]]
        ts_ok = (hj[["T_S_flag", "S_S_flag", "T_B_flag", "S_B_flag"]] == 0).all(axis=1)
        low = dd["Bottom_DO"] < 3
        eps = SC.episodes(dd.index, low.to_numpy(), "daily")
        _, xb, known = SC.on_grid(dd.index, low.to_numpy(), "daily")   # outages bridged
        runs = SC._runs(xb)
        best = max((b - a for a, b in runs), default=0)
        # how much of the longest bridged run is observed
        la, lb = max(runs, key=lambda r: r[1] - r[0]) if runs else (0, 0)
        best_missing = int((~known[la:lb]).sum())
        best_observed = max((b - a for a, b in SC._runs(xb & known)), default=0)
        rows.append({
            "year": y, "days_observed": len(dd), "JAS_days_observed": len(jas),
            "days_DO_lt3": int(low.sum()), "days_DO_lt2": int((dd["Bottom_DO"] < 2).sum()),
            "hours_DO_lt3": int((obs_h["Bottom_DO"] < 3).sum()),
            "hours_DO_lt2": int((obs_h["Bottom_DO"] < 2).sum()),
            "JAS_hours_observed": len(obs_h),
            "min_daily_DO": round(dd["Bottom_DO"].min(), 2),
            "date_min": dd["Bottom_DO"].idxmin().date() if len(dd) else None,
            "first_day_lt3": dd.index[low][0].date() if low.any() else None,
            "last_day_lt3": dd.index[low][-1].date() if low.any() else None,
            "longest_run_lt3_days": best, "longest_run_missing_days": best_missing,
            "longest_observed_run_lt3_days": best_observed, "episodes_lt3": len(eps),
            "JAS_mean_DO": round(jas["Bottom_DO"].mean(), 2),
            "JAS_mean_Drho": round(hj.loc[ts_ok, "Drho"].mean(), 2),
            "JAS_mean_DT": round(hj.loc[ts_ok, "DT"].mean(), 2),
            "JAS_Drho_hours_observed": int(ts_ok.sum()),
        })
    t = save(pd.DataFrame(rows), "severity_by_year")
    print("== hypoxia severity by year (daily low DO, observed days; Drho/DT: Jul-Sep mean of observed hours)")
    print(t.to_string(index=False))


# ------------------------------------------------------------------
def _neff_pair(x, y):
    """Pyper and Peterman (1998) effective n for the correlation of two
    autocorrelated series. x, y: values on a regular time axis, NaN where a
    value is missing. n = number of complete pairs; the autocorrelations use
    the pairs that are k steps apart on the time axis, so gaps are not closed
    up (days around a gap are not treated as neighbours)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(ok, x, np.nan), np.where(ok, y, np.nan)
    n = int(ok.sum())
    kmax = max(1, n // 5)
    rx = [pd.Series(x).autocorr(k) for k in range(1, kmax + 1)]
    ry = [pd.Series(y).autocorr(k) for k in range(1, kmax + 1)]
    inv = 1 / n + 2 / n * np.nansum(np.array(rx) * np.array(ry))
    return float(min(n, max(3.0, 1 / inv)))


def _r_ci(x, y):
    """r of the complete pairs, effective n, Fisher 95% interval and p. x, y on
    a regular time axis with NaN for missing values (see _neff_pair)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r = float(np.corrcoef(x[ok], y[ok])[0, 1])
    ne = _neff_pair(x, y)
    z, se = np.arctanh(r), 1 / np.sqrt(max(ne - 3, 1))
    p = 2 * stats.norm.sf(abs(z) / se)
    return r, ne, float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se)), float(p)


def river():
    h = D.load("hourly")
    q = pd.read_csv(C.RIVER_FILE, usecols=["time", "discharge"])
    q["time"] = pd.to_datetime(q["time"], utc=True)
    q = q.set_index("time")["discharge"]
    def anom(x, years):
        """Monthly means removed (calendar-month means of the given years)."""
        b = x[x.index.year.isin(years)].dropna()
        return x - b.groupby(b.index.month).mean().reindex(x.index.month).to_numpy()

    rows, curves = [], []
    for label, years in [("2019-2022 (training)", [2019, 2020, 2021, 2022]),
                         ("2019-2025 (all)", list(range(2019, 2026)))]:
        do_h = h.loc[h.index.year.isin(years) & ~h["target_filled"], "Bottom_DO"]
        do_d = do_h.resample("D").mean().dropna()
        do_d = do_d[do_h.resample("D").count().reindex(do_d.index) >= 18]
        q_d = q.resample("D").mean()
        qy = years + [min(years) - 1]   # discharge also from the year before (lags)
        do_a, q_a = anom(do_d, years), anom(q_d, qy)
        hourly_series = {"raw": (do_h, q), "monthly means removed": (anom(do_h, years), anom(q, qy))}
        for kind, xs, qs in [("raw", do_d, q_d), ("monthly means removed", do_a, q_a)]:
            for lag in range(0, 366):
                qq = qs.reindex(xs.index - pd.Timedelta(days=lag)).to_numpy()
                ok = np.isfinite(qq) & np.isfinite(xs.to_numpy())
                r = np.corrcoef(xs.to_numpy()[ok], qq[ok])[0, 1] if ok.sum() > 30 else np.nan
                curves.append({"years": label, "series": kind, "lag_days": lag,
                               "lag_hours": lag * 24, "r": r, "n": int(ok.sum())})
            # the model lag on the hourly series
            dh, qh = hourly_series[kind]
            for lag_h in [0, 720, 2160, C.RIVER_LAG_HOURS]:
                qq = qh.reindex(dh.index - pd.Timedelta(hours=lag_h)).to_numpy()
                ok = np.isfinite(qq) & np.isfinite(dh.to_numpy())
                # effective n from daily means (hourly autocorrelation is close to 1)
                # the hourly discharge is lagged first and then averaged by day
                ql = qh.copy()
                ql.index = ql.index + pd.Timedelta(hours=lag_h)
                qd = ql.resample("D").mean().reindex(xs.index).to_numpy()
                okd = np.isfinite(qd) & np.isfinite(xs.to_numpy())
                r_h = float(np.corrcoef(dh.to_numpy()[ok], qq[ok])[0, 1])
                # both series on the full calendar-day axis (NaN on days without a pair)
                full = pd.date_range(xs.index.min(), xs.index.max(), freq="D")
                r_d, ne, lo, hi, p = _r_ci(
                    pd.Series(np.where(okd, xs.to_numpy(), np.nan), index=xs.index).reindex(full).to_numpy(),
                    pd.Series(np.where(okd, qd, np.nan), index=xs.index).reindex(full).to_numpy())
                z, se = np.arctanh(r_h), 1 / np.sqrt(max(ne - 3, 1))
                rows.append({"years": label, "series": kind, "lag_hours": lag_h,
                             "r_hourly": round(r_h, 3), "n_hours": int(ok.sum()),
                             "r_daily": round(r_d, 3), "n_days": int(okd.sum()),
                             "n_eff": round(ne, 1),
                             "ci_lo": round(float(np.tanh(z - 1.96 * se)), 3),
                             "ci_hi": round(float(np.tanh(z + 1.96 * se)), 3),
                             "p": round(float(2 * stats.norm.sf(abs(z) / se)), 4)})
    cv = save(pd.DataFrame(curves), "river_crosscorr_curve")
    t = save(pd.DataFrame(rows), "river_crosscorr_lags")
    print("== DO vs Connecticut River discharge (DO at t, discharge at t - lag)")
    print(t.to_string(index=False))
    print("\n== strongest correlation (largest |r|) in the original window (0-133 d) and over a full year")
    for (yrs, kind), g in cv.groupby(["years", "series"], sort=False):
        w1 = g[g["lag_days"] <= 133]
        a, b = w1.loc[w1["r"].abs().idxmax()], g.loc[g["r"].abs().idxmax()]
        neg = g.loc[g["r"].idxmin()]
        print(f"{yrs:22s} {kind:22s} 0-133 d: r {a.r:+.3f} at {a.lag_days:.0f} d | "
              f"0-365 d: r {b.r:+.3f} at {b.lag_days:.0f} d | most negative r {neg.r:+.3f} at {neg.lag_days:.0f} d | "
              f"r at 130 d {g.loc[g.lag_days == 130, 'r'].iloc[0]:+.3f}")
    g = cv[(cv.years == "2019-2022 (training)")]
    print("\nr by lag (days), training years:")
    print(g.pivot(index="lag_days", columns="series", values="r").iloc[::15].round(3).T.to_string())


# ------------------------------------------------------------------
def vif():
    rows, corr_rows = [], []
    for res in ["daily", "hourly"]:
        df = D.load(res)
        tr = df[df.index.year.isin([2019, 2020, 2021, 2022])]
        sets = {"all": C.FEATURES[res]["all"]}
        # one_strat: Drho only; ts_strat: T_S + Drho
        for s in ["one_strat", "ts_strat"]:
            if s in C.FEATURES[res]:
                sets[s] = C.FEATURES[res][s]
        # correlation of every predictor with bottom DO at issue time and at
        # the headline leads (training years)
        cols = C.FEATURES[res]["all"]
        X = tr[cols]
        # bottom DO as the target: training years only and no climatology-filled
        # targets
        y = df["DO_B"].where(~df["target_filled"] & df.index.year.isin([2019, 2020, 2021, 2022]))
        crow = {"resolution": res, "lead": 0}
        cr = [dict(crow, variable=c, r=round(float(X[c].corr(y.reindex(tr.index))), 3)) for c in cols]
        for L in C.HEADLINE_LEADS[res]:
            fut = y.shift(-L).reindex(tr.index)
            cr += [{"resolution": res, "lead": L, "variable": c,
                    "r": round(float(X[c].corr(fut)), 3)} for c in cols]
        corr_rows.extend(cr)
        for name, cols in sets.items():
            X = tr[cols].dropna()
            R = X.corr()
            v = np.diag(np.linalg.inv(R.to_numpy()))
            if name == "all":
                save(R.round(3).reset_index().rename(columns={"index": "variable"}),
                     f"corr_matrix_{res}")
                print(f"== {res} predictor correlations, training years 2019-2022 (n = {len(X)})")
                print(R.round(2).to_string())
            for c, x in zip(cols, v):
                rows.append({"resolution": res, "set": name, "variable": c, "VIF": round(float(x), 1)})
    t = save(pd.DataFrame(rows), "vif")
    print("\n== variance inflation factors")
    print(t.pivot_table(index=["resolution", "variable"], columns="set", values="VIF").to_string())
    c = save(pd.DataFrame(corr_rows), "corr_with_DO_B")
    print("\n== correlation with bottom DO at issue time (lead 0) and at the headline leads, 2019-2022")
    print(c.pivot_table(index=["resolution", "variable"], columns="lead", values="r").to_string())


# ------------------------------------------------------------------
GROUP_OF = {"Bottom_DO": "memory", "T_S": "stratification", "rho_S": "stratification",
            "DT": "stratification", "Drho": "stratification", "u_wind": "wind",
            "v_wind": "wind", "u_wind_dmean": "wind", "v_wind_dmean": "wind",
            "tide": "tide", "tide_range": "tide", "Conn_R": "river", "Conn_R_dmean": "river",
            "Julian_Sin": "season", "Julian_Cos": "season"}


def tftimp():
    rows, comp = [], []
    for res, leads in [("daily", [7, 14, 28]), ("hourly", [168])]:
        for H in leads:
            parts = []
            for s in C.SEEDS:
                f = C.RESULTS_DIR / "importance" / f"{res}__tft__all__H{H}__seed{s}.csv"
                parts.append(pd.read_csv(f).assign(seed=s))
            a = pd.concat(parts)
            # raw weights (each block sums to 1 in the files)
            st = a.groupby(["block", "variable"])["importance"].agg(["mean", "min", "max", "std"])
            for (blk, var), r in st.iterrows():
                rows.append({"resolution": res, "H": H, "block": blk, "variable": var,
                             "raw_mean": r["mean"], "raw_min": r["min"], "raw_max": r["max"],
                             "raw_sd": r["std"]})
            # encoder without the relative time index, renormalized, by group
            e = a[(a["block"] == "encoder") & (a["variable"] != "relative_time_idx")].copy()
            e["w"] = e["importance"] / e.groupby("seed")["importance"].transform("sum")
            e["group"] = e["variable"].map(GROUP_OF)
            g = e.groupby(["seed", "group"])["w"].sum().unstack()
            ranks = g.rank(axis=1, ascending=False)
            rt = a[(a["block"] == "encoder") & (a["variable"] == "relative_time_idx")]["importance"]
            for tree in ["rf", "xgb"]:
                L = H
                f = C.RESULTS_DIR / "importance" / f"{res}__{tree}__all__lead{L}.csv"
                ti = pd.read_csv(f).set_index("group")["rmse_increase_mean"]
                common = [x for x in g.columns if x in ti.index]
                rho_seeds = [stats.spearmanr(g.loc[s, common], ti[common])[0] for s in g.index]
                rho_mean = stats.spearmanr(g[common].mean(), ti[common])[0]
                comp.append({"resolution": res, "H": H, "tree": tree,
                             "spearman_mean_tft_vs_tree": round(rho_mean, 2),
                             "spearman_per_seed_min": round(min(rho_seeds), 2),
                             "spearman_per_seed_max": round(max(rho_seeds), 2),
                             "tft_order": " > ".join(g[common].mean().sort_values(ascending=False).index),
                             "tree_order": " > ".join(ti[common].sort_values(ascending=False).index)})
            print(f"\n== TFT {res} H{H}: encoder weight of the relative time index (raw) "
                  f"mean {rt.mean():.3f}, range {rt.min():.3f}-{rt.max():.3f}")
            print("encoder share by group without it (mean [min-max] over 5 seeds); rank per seed:")
            summ = pd.DataFrame({"mean": g.mean(), "min": g.min(), "max": g.max(),
                                 "ranks": ranks.apply(lambda c: "/".join(str(int(x)) for x in c))})
            print(summ.sort_values("mean", ascending=False).round(3).to_string())
            dec = a[a["block"] == "decoder"].groupby("variable")["importance"].agg(["mean", "min", "max"])
            print("decoder weights (raw):", "; ".join(f"{i} {r['mean']:.2f} [{r['min']:.2f}-{r['max']:.2f}]"
                                                    for i, r in dec.iterrows()))
    save(pd.DataFrame(rows), "tft_importance_seeds")
    t = save(pd.DataFrame(comp), "importance_agreement")
    print("\n== agreement of TFT encoder group shares with tree permutation importance (6 groups)")
    print(t.to_string(index=False))


# ------------------------------------------------------------------
def _firth_bfgs(X, y, starts):
    """Second solver for firth_fit: quasi-Newton (BFGS) maximization of the
    penalized log-likelihood with its exact gradient (the modified score),
    without the +-30 limit on the linear predictor. X includes the constant.
    Returns (coefficients, largest absolute gradient) of the better start."""
    def f(b):
        eta = X @ b
        w = special.expit(eta) * special.expit(-eta)
        info = (X * w[:, None]).T @ X
        s, ld = np.linalg.slogdet(info)
        if s <= 0 or not np.isfinite(ld):
            return np.inf, np.full(len(b), np.nan)
        h = w * np.einsum("ij,jk,ik->i", X, np.linalg.pinv(info), X)
        return (-(np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * ld),
                -(X.T @ (y - special.expit(eta) + h * (0.5 - special.expit(eta)))))

    best = (None, np.inf)
    for b0 in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = optimize.minimize(lambda b: f(b) if np.isfinite(f(b)[0]) else (1e300, np.zeros(len(b))),
                                  b0, jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 5000})
        v, g = f(r.x)
        g = np.abs(g).max() if np.isfinite(v) and np.isfinite(g).all() else np.inf
        if g < best[1]:
            best = (r.x, g)
    return best


def firth_fit(X, y, iters=1000, tol=1e-8, halvings=30, gtol=1e-6):
    """Firth (1993) penalized logistic regression: finite estimates when the
    outcome is (quasi-)separated, as it is when errors are rare.
    First solver: Newton steps on the penalized likelihood with step-halving
    (a step is halved until the penalized log-likelihood does not decrease),
    converged when the largest Newton step is below tol. If it has not
    converged after iters iterations, a second solver (_firth_bfgs) is tried,
    converged when the largest absolute gradient is below gtol.
    Returns (coefficients, status):
      "ok"      first solver converged
      "ok2"     second solver converged (mostly resamples with one or two
                hypoxic targets, where the design is almost rank deficient)
      "rank"    the design matrix is rank deficient: coefficients not
                identified (NaN)
      "noconv"  neither solver converged; the last iterate of the first solver
                is returned."""
    X = np.column_stack([np.ones(len(X)), X])
    k = X.shape[1]
    if np.linalg.matrix_rank(X) < k:
        return np.full(k, np.nan), "rank"

    def parts(b):
        eta = np.clip(X @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = p * (1 - p)
        info = (X * w[:, None]).T @ X
        sign, ld = np.linalg.slogdet(info)
        pll = float(np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * ld) if sign > 0 else -np.inf
        return p, w, info, pll

    b = np.zeros(k)
    p, w, info, cur = parts(b)
    for _ in range(iters):
        inv = np.linalg.pinv(info)
        h = w * np.einsum("ij,jk,ik->i", X, inv, X)
        step = inv @ (X.T @ (y - p + h * (0.5 - p)))
        m = np.abs(step).max()
        if m < tol:
            return b, "ok"
        if m > 5:
            step *= 5 / m
        for _ in range(halvings):
            new = parts(b + step)
            if new[3] >= cur - 1e-10 * (1 + abs(cur)):
                break
            step = step / 2
        b = b + step
        p, w, info, cur = new
    b2, g = _firth_bfgs(X, y, [b, np.zeros(k)])
    if g < gtol:
        return b2, "ok2"
    return b, "noconv"


def firth_logit(X, y):
    """Coefficients of firth_fit (NaN when the design matrix is rank deficient)."""
    return firth_fit(X, y)[0]


def logit():
    """logit P(correct state) ~ DO_issue + dDO + |DO_target - 3| (Firth), with
    moving-block bootstrap intervals (block = lead). The same model is fitted
    to a null forecast (the model's own errors, circularly shifted in time
    inside each calendar quarter: scoring.season_shift).
    Resamples without a hypoxic target (or with hypoxic targets only) make the
    third predictor a linear combination of the first two: such rank-deficient
    fits are counted and left out of the intervals. Fits that converge with
    neither solver of firth_fit are counted and left out as well, in the
    bootstrap intervals and in the null median and range; the interval that
    keeps them at the last iterate of the first solver is saved as a
    sensitivity analysis (columns *_lo_kept, *_hi_kept)."""
    names = ["const", "DO_issue", "dDO", "dist_to_3"]
    rows = []
    for res, leads in [("daily", [7, 14, 28]), ("hourly", [168])]:
        nb_boot, n_null = (500, C.STATE_SPACE_NULL_REPS) if res == "daily" else (200, C.STATE_SPACE_NULL_REPS)
        for fold in FOLDS:
            _, wide, _, keys = tables(res, fold)
            for L in leads:
                w = wide[wide["lead"] == L].sort_values("target_time").reset_index(drop=True)
                y, x0 = w["y_obs"].to_numpy(), w["do_issue"].to_numpy()
                X = np.column_stack([x0, y - x0, np.abs(y - 3)])
                idx = SC.block_indices(len(y), max(L, C.MIN_BLOCK[res]), nb_boot,
                                       np.random.default_rng(0))
                for key in [k for k in keys if k != "persistence:ref"]:
                    p = w[key].to_numpy()
                    ok = ((p < 3) == (y < 3)).astype(float)
                    b, st = firth_fit(X, ok)
                    fits = [firth_fit(X[i], ok[i]) for i in idx]
                    bb = np.array([f[0] for f in fits])
                    sb = np.array([f[1] for f in fits])
                    out = {"resolution": res, "fold": fold, "lead": L, "key": key,
                           "n": len(y), "errors": int((ok == 0).sum()),
                           "unstable": bool(st not in ("ok", "ok2") or np.abs(b[1:]).max() > 20),   # near-separated fit
                           "max_abs_slope": float(np.abs(b[1:]).max()), "point_status": st,
                           "boot_n": nb_boot, "boot_rank_deficient": int((sb == "rank").sum()),
                           "boot_second_solver": int((sb == "ok2").sum()),
                           "boot_not_converged": int((sb == "noconv").sum())}
                    for j, v in enumerate(names[1:], start=1):
                        out[f"b_{v}"] = b[j]
                        out[f"b_{v}_lo"], out[f"b_{v}_hi"] = np.nanpercentile(
                            np.where(sb == "noconv", np.nan, bb[:, j]), [2.5, 97.5])
                        out[f"b_{v}_lo_kept"], out[f"b_{v}_hi_kept"] = np.nanpercentile(bb[:, j], [2.5, 97.5])
                    # null forecast
                    e = p - y
                    rng = np.random.default_rng(1)
                    nb = []
                    for _ in range(n_null):
                        okn = (((y + SC.season_shift(w["target_time"], e, L, rng)) < 3)
                               == (y < 3)).astype(float)
                        nb.append(firth_fit(X, okn))
                    out["null_n"] = n_null
                    out["null_second_solver"] = sum(f[1] == "ok2" for f in nb)
                    out["null_not_converged"] = sum(f[1] == "noconv" for f in nb)
                    nb = np.array([f[0] if f[1] != "noconv" else np.full(len(names), np.nan) for f in nb])
                    for j, v in enumerate(names[1:], start=1):
                        out[f"null_b_{v}"] = float(np.nanmedian(nb[:, j]))
                        out[f"null_b_{v}_lo"], out[f"null_b_{v}_hi"] = np.nanpercentile(nb[:, j], [2.5, 97.5])
                    rows.append(out)
    t = save(pd.DataFrame(rows), "logit_correct_state")
    print("== Firth logit P(correct state at 3 mg/L) ~ DO_issue + dDO + |DO_target - 3|;"
          " model: estimate [block-bootstrap 95%]; null: median [2.5-97.5%] over time shifts")
    for _, r in t.iterrows():
        f = lambda v, pre="": f"{r[pre + 'b_' + v]:+.2f} [{r[pre + 'b_' + v + '_lo']:+.2f}, {r[pre + 'b_' + v + '_hi']:+.2f}]"
        print(f"{r.resolution:6s} {r.fold:7s} {int(r.lead):3d} {r.key:16s} err {int(r.errors):4d} | "
              f"DO_issue {f('DO_issue')} dDO {f('dDO')} dist {f('dist_to_3')} | "
              f"null dist {f('dist_to_3', 'null_')} null DO_issue {f('DO_issue', 'null_')}")


# ------------------------------------------------------------------
def onset():
    rows = []
    for res, leads in [("daily", [7, 14, 28]), ("hourly", [168])]:
        for fold in FOLDS:
            for L in leads:
                wt, probs = jas_probs(res, fold, L, 3.0)
                sel = (wt["do_issue"] >= 3).to_numpy()
                o_all = (wt["y_obs"].to_numpy() < 3).astype(float)
                o = o_all[sel]
                pr = {k: v[sel] for k, v in probs.items()}
                block = max(L, C.MIN_BLOCK[res])
                # Blocks are drawn from the complete Jul-Sep series in time order
                # and the oxygenated issue times are selected inside each
                # resample. (Selecting first would treat days that are far
                # apart as neighbours of one block.)
                idx = SC.block_indices(len(o_all), block, C.N_BOOT, np.random.default_rng(C.BOOT_SEED))
                sb = sel[idx]
                nsel = sb.sum(axis=1)
                keep = nsel > 0
                boot = {k: (((v[idx] - o_all[idx]) ** 2) * sb).sum(axis=1)[keep] / nsel[keep]
                        for k, v in probs.items()}
                ref = "climatology:ref"
                for k, pk in pr.items():
                    s, _ = SC.probability_scores(o.astype(bool), pk)
                    r = {"resolution": res, "fold": fold, "lead": L, "key": k,
                         "n_oxygenated_issue": int(sel.sum()), "onsets": int(o.sum()), **s}
                    if k != ref and ref in pr:
                        d = boot[k] - boot[ref]
                        r["brier_minus_clim"] = s["brier"] - float(np.mean((pr[ref] - o) ** 2))
                        r["lo"], r["hi"] = np.percentile(d, [2.5, 97.5])
                        r["dm_p"] = SC.dm_test(o, pk, pr[ref], L)[1]
                    rows.append(r)
    t = save(pd.DataFrame(rows), "probability_onset")
    print("== P(onset): Jul-Sep targets with DO >= 3 at issue, event DO < 3 at target")
    print(t.round(3).to_string(index=False))


# ------------------------------------------------------------------
def seeds():
    rows = []
    for res in ["daily", "hourly"]:
        for fold in FOLDS:
            d = C.RESULTS_DIR / res / fold
            sd = pd.read_csv(d / "seeds.csv")
            sd = sd[sd["key"].isin(["tst:all", "tft:all"])]
            ct = pd.read_csv(d / "continuous.csv")
            for (L, per), g in sd.groupby(["lead", "period"]):
                if L not in C.HEADLINE_LEADS[res]:
                    continue
                c = ct[(ct["lead"] == L) & (ct["period"] == per)].set_index("key")["RMSE"]
                for nk, gg in g.groupby("key"):
                    r = gg["RMSE"].to_numpy()
                    for other in LEARNED + ["climatology:ref"]:
                        if other == nk or other not in c.index:
                            continue
                        rows.append({"resolution": res, "fold": fold, "lead": L, "period": per,
                                     "neural": nk, "seed_mean": r.mean(), "seed_sd": r.std(ddof=1),
                                     "seed_min": r.min(), "seed_max": r.max(),
                                     "ensemble": c.get(nk, np.nan), "other": other,
                                     "other_rmse": c[other],
                                     "gap_ensemble_minus_other": c.get(nk, np.nan) - c[other],
                                     "seeds_better_than_other": int((r < c[other]).sum()),
                                     "n_seeds": len(r)})
    t = save(pd.DataFrame(rows), "seed_vs_model_gaps")
    t["depends_on_seed"] = (t["seeds_better_than_other"] > 0) & \
        (t["seeds_better_than_other"] < t["n_seeds"])
    print("== single-seed TST/TFT RMSE vs the other models: comparisons where the order depends on the seed")
    print(t[t["depends_on_seed"]].round(3).to_string(index=False))
    print("\ncount of comparisons that depend on the seed / total:",
          int(t["depends_on_seed"].sum()), "/", len(t))


# ------------------------------------------------------------------
def _neff(e):
    n = len(e)
    s = pd.Series(e)
    tot = 0.0
    for k in range(1, n // 2):
        r = s.autocorr(k)
        if not np.isfinite(r) or r <= 0:
            break
        tot += (1 - k / n) * r
    return n / (1 + 2 * tot)


def neff():
    rows = []
    for res in ["daily", "hourly"]:
        for fold in FOLDS:
            _, wide, _, keys = tables(res, fold)
            for L in C.HEADLINE_LEADS[res]:
                w = wide[wide["lead"] == L].sort_values("target_time")
                for per in ["Full", "JAS"]:
                    ww = w[SC.months(w["target_time"]).isin(C.PERIODS[per])]
                    ne = {k: _neff((ww[k] - ww["y_obs"]).to_numpy()) for k in LEARNED if k in ww}
                    step = L if res == "daily" else L
                    rows.append({"resolution": res, "fold": fold, "lead": L, "period": per,
                                 "n": len(ww), "n_over_lead": round(len(ww) / step, 1),
                                 "neff_errors_median": round(float(np.median(list(ne.values()))), 1),
                                 "neff_errors_min": round(min(ne.values()), 1),
                                 "neff_errors_max": round(max(ne.values()), 1),
                                 "neff_obs": round(_neff((ww["y_obs"] - ww["y_obs"].mean()).to_numpy()), 1)})
    t = save(pd.DataFrame(rows), "effective_sample_size")
    print("== effective sample size (n / (1 + 2 sum of positive error autocorrelations))")
    print(t.to_string(index=False))


# ------------------------------------------------------------------
def qc():
    h = D.load("hourly")
    index = pd.date_range(D.read_raw(C.RAW_BTM).index.min().floor("1h"),
                          pd.Timestamp(C.END_TIME, tz="UTC"), freq="1h", name="time")
    ref = index.year.isin(C.PREP_REFERENCE_YEARS)
    rows = []
    for path, sfx in [(C.RAW_BTM, "B"), (C.RAW_SFC, "S")]:
        mean, _ = D.hourly_means(D.read_raw(path), index)
        clean, rej = D.qc_observed(mean, ref)
        for v in C.QC_DELTA_VARS:
            d = mean[v].diff()
            thr = np.nanpercentile(np.abs(d[ref]), C.QC_DELTA_PERCENTILE)
            for y in sorted(set(index.year)):
                m = index.year == y
                jas = m & index.month.isin([7, 8, 9])
                r = {"variable": f"{v}_{sfx}", "threshold_per_hour": round(float(thr), 3),
                     "year": y, "observed_hours": int(mean.loc[m, v].notna().sum()),
                     "rejected": int(rej.loc[m, v].sum()),
                     "rejected_JAS": int(rej.loc[jas, v].sum())}
                r["rejected_pct"] = round(100 * r["rejected"] / max(r["observed_hours"], 1), 2)
                if v == "DO":
                    r["rejected_below_3"] = int((rej.loc[m, v] & (mean.loc[m, v] < 3)).sum())
                    r["rejected_below_2"] = int((rej.loc[m, v] & (mean.loc[m, v] < 2)).sum())
                rows.append(r)
    t = save(pd.DataFrame(rows), "qc_rejected_by_year")
    print("== values removed by the 99th-percentile hourly-change rule")
    print(t.to_string(index=False))
    # how the bottom-DO target was affected, per year
    tot = t.groupby("variable")[["observed_hours", "rejected"]].sum()
    tot["pct"] = (100 * tot["rejected"] / tot["observed_hours"]).round(2)
    print(tot.to_string())


# ------------------------------------------------------------------
ALPHAS = np.round(np.arange(0.02, 0.99, 0.02), 2)
SHOW_ALPHAS = [0.1, 0.2, 0.3, 0.5]


def _value(obs, act, alpha):
    """Relative economic value (Richardson 2000) per case, loss L = 1, cost =
    alpha. obs, act: (..., n) boolean. Returns V with the same leading shape.
    V is undefined (NaN) when the sample has no event or only events (s = 0 or
    s = 1): the reference and the perfect forecast then cost the same. Such
    bootstrap resamples are left out of the intervals, for all forecasts alike."""
    s = obs.mean(axis=-1)
    e_fc = np.where(act, alpha, np.where(obs, 1.0, 0.0)).mean(axis=-1)
    e_cl = np.minimum(alpha, s)
    e_pf = alpha * s
    den = e_cl - e_pf
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-12, (e_cl - e_fc) / den, np.nan)


def costloss(season=False):
    """season=True: the same analysis with probabilities from Jul-Sep validation
    residuals only, saved as costloss_*_jas_residuals.csv (sensitivity analysis)."""
    sfx = "_jas_residuals" if season else ""
    rows, curves = [], []
    n_boot = 2000
    for res, leads in [("daily", [7, 14, 28]), ("hourly", [168])]:
        for fold in FOLDS:
            for L in leads:
                for thr in [2.0, 3.0]:
                    wt, probs = jas_probs(res, fold, L, thr, season)
                    obs = wt["y_obs"].to_numpy() < thr
                    n = len(obs)
                    block = max(L, C.MIN_BLOCK[res])
                    idx = SC.block_indices(n, block, n_boot, np.random.default_rng(C.BOOT_SEED))
                    ob = obs[idx]
                    val = {}
                    for key in probs:
                        det = wt[key].to_numpy() < thr
                        for form in ["probability", "deterministic"]:
                            vv, vb = [], []
                            for a in ALPHAS:
                                act = (probs[key] >= a) if form == "probability" else det
                                vv.append(float(_value(obs, act, a)))
                                if a in SHOW_ALPHAS:
                                    vb.append(_value(ob, act[idx], a))
                            vv = np.array(vv)
                            val[(key, form)] = (vv, vb)
                            for a, v in zip(ALPHAS, vv):
                                curves.append({"resolution": res, "fold": fold, "lead": L,
                                               "threshold": thr, "key": key, "form": form,
                                               "alpha": a, "V": v})
                    for (key, form), (vv, vb) in val.items():
                        ref = ("climatology:ref", form)   # like with like
                        pos = ALPHAS[vv > 0]
                        r = {"resolution": res, "fold": fold, "lead": L, "threshold": thr,
                             "key": key, "form": form, "n": n, "base_rate": round(obs.mean(), 3),
                             "V_max": round(float(np.nanmax(vv)), 3),
                             "alpha_at_max": float(ALPHAS[int(np.nanargmax(vv))]),
                             "alpha_V_pos": f"{pos.min():.2f}-{pos.max():.2f}" if len(pos) else "none"}
                        for a, b in zip(SHOW_ALPHAS, vb):
                            v0 = vv[list(ALPHAS).index(a)]
                            lo, hi = np.nanpercentile(b, [2.5, 97.5])
                            r[f"V{a}"] = round(v0, 3)
                            r[f"V{a}_ci"] = f"[{lo:.2f}, {hi:.2f}]"
                            r[f"V{a}_lo"], r[f"V{a}_hi"] = round(float(lo), 9), round(float(hi), 9)   # used for every decision; 9 decimals remove floating-point noise (1e-16) around an exact 0
                            if key != "climatology:ref" and ref in val:
                                rb = val[ref][1][SHOW_ALPHAS.index(a)]
                                dlo, dhi = np.nanpercentile(b - rb, [2.5, 97.5])
                                r[f"V{a}_minus_clim"] = round(v0 - val[ref][0][list(ALPHAS).index(a)], 3)
                                r[f"V{a}_minus_clim_exact"] = round(float(v0 - val[ref][0][list(ALPHAS).index(a)]), 9)
                                r[f"V{a}_minus_clim_ci"] = f"[{dlo:.2f}, {dhi:.2f}]"
                                r[f"V{a}_minus_clim_lo"], r[f"V{a}_minus_clim_hi"] = round(float(dlo), 9), round(float(dhi), 9)
                        rows.append(r)
    save(pd.DataFrame(curves), "costloss_curves" + sfx)
    t = save(pd.DataFrame(rows), "costloss_value" + sfx)
    print("== relative economic value V (1 = perfect, 0 = base-rate decision), Jul-Sep targets"
          + (", probabilities from Jul-Sep validation residuals" if season else ""))
    for (res, fold, thr), g in t.groupby(["resolution", "fold", "threshold"], sort=False):
        print(f"\n-- {res} {fold} (test {TEST_YEAR[fold]}), event DO < {thr}")
        cols = ["lead", "key", "form", "base_rate", "V_max", "alpha_at_max", "alpha_V_pos"] + \
               [c for a in SHOW_ALPHAS for c in (f"V{a}", f"V{a}_ci", f"V{a}_minus_clim_ci")]
        print(g[[c for c in cols if c in g.columns]].to_string(index=False))


def agree():
    """Do the two significance tests (block bootstrap and Diebold-Mariano)
    agree? For every comparison in the score tables
    (skill against climatology and persistence; paired RMSE differences
    between models), main models, both years, every lead; skills: full year
    and the four seasons; paired differences: full year and Jul-Sep: DM p < 0.05 against the 95% moving-block bootstrap interval of the
    same difference excluding 0."""
    rows = []
    for res in ["daily", "hourly"]:
        for fold in FOLDS:
            c = pd.read_csv(C.RESULTS_DIR / res / fold / "continuous.csv")
            c = c[c["key"].isin(MAIN_KEYS)]
            for ref in ["climatology", "persistence"]:
                x = c[c["key"] != f"{ref}:ref"].dropna(subset=[f"dm_{ref}_p"])
                rows.append(pd.DataFrame({
                    "resolution": res, "fold": fold, "comparison": f"skill vs {ref}",
                    "period": x["period"], "lead": x["lead"],
                    "dm": x[f"dm_{ref}_p"] < 0.05,
                    "boot": (x[f"skill_{ref}_lo"] > 0) | (x[f"skill_{ref}_hi"] < 0)}))
            pw = pd.read_csv(C.RESULTS_DIR / res / fold / "pairwise.csv")
            pw = pw[pw["a"].isin(MAIN_KEYS) & pw["b"].isin(MAIN_KEYS)].dropna(subset=["dm_p"])
            rows.append(pd.DataFrame({
                "resolution": res, "fold": fold, "comparison": "paired difference",
                "period": pw["period"], "lead": pw["lead"], "dm": pw["dm_p"] < 0.05,
                "boot": (pw["lo"] > 0) | (pw["hi"] < 0)}))
    a = pd.concat(rows, ignore_index=True)
    g = a.groupby(["resolution", "comparison"])
    t = pd.DataFrame({
        "n": g.size(),
        "both significant": g.apply(lambda d: int((d.dm & d.boot).sum())),
        "neither": g.apply(lambda d: int((~d.dm & ~d.boot).sum())),
        "DM only": g.apply(lambda d: int((d.dm & ~d.boot).sum())),
        "bootstrap only": g.apply(lambda d: int((~d.dm & d.boot).sum()))}).reset_index()
    tot = t.drop(columns=["resolution", "comparison"]).sum()
    t = pd.concat([t, pd.DataFrame([{"resolution": "all", "comparison": "all", **tot}])],
                  ignore_index=True)
    t["agreement %"] = (100 * (t["both significant"] + t["neither"]) / t["n"]).round(1)
    save(t, "dm_vs_bootstrap")
    print("== DM p < 0.05 vs 95% block-bootstrap interval excluding 0 (all comparisons, "
          "both test years, full year and Jul-Sep, all leads)")
    print(t.to_string(index=False))


IMP_GROUPS = ["memory", "stratification", "season", "river", "wind", "tide"]


def _imp_one(res, model, L, split):
    """Group importance of one model: (mean, min, max) per group, as a share
    of the total. Trees and TST: grouped block-permutation RMSE increase
    (negative increases set to 0 before the shares); TST and TFT over the 5
    seeds. TFT: encoder variable-selection weight without the relative time
    index, renormalized."""
    d = C.RESULTS_DIR / "importance"
    sfx = "__val" if split == "val" else ""
    if model in ("rf", "xgb"):
        t = pd.read_csv(d / f"{res}__{model}__all__lead{L}{sfx}.csv").set_index("group")
        v = t["rmse_increase_mean"].reindex(IMP_GROUPS).clip(lower=0)
        s = v / v.sum()
        return pd.DataFrame({"mean": s, "min": s, "max": s, "raw": t["rmse_increase_mean"].reindex(IMP_GROUPS)})
    parts = []
    for seed in C.SEEDS:
        if model == "tst":
            f = d / f"{res}__tst__all__lead{L}__seed{seed}{sfx}.csv"
            if not f.exists():
                return None
            t = pd.read_csv(f).set_index("group")["rmse_increase_mean"].reindex(IMP_GROUPS)
            parts.append((t.clip(lower=0) / t.clip(lower=0).sum()).rename(seed).to_frame().assign(raw=t))
        else:
            f = d / f"{res}__tft__all__H{L}__seed{seed}{sfx}.csv"
            a = pd.read_csv(f)
            e = a[(a["block"] == "encoder") & (a["variable"] != "relative_time_idx")].copy()
            e["w"] = e["importance"] / e["importance"].sum()
            g = e.groupby(e["variable"].map(GROUP_OF))["w"].sum().reindex(IMP_GROUPS)
            parts.append(g.rename(seed).to_frame().assign(raw=np.nan))
    sh = pd.concat([p.iloc[:, 0] for p in parts], axis=1)
    raw = pd.concat([p["raw"] for p in parts], axis=1).mean(axis=1)
    return pd.DataFrame({"mean": sh.mean(axis=1), "min": sh.min(axis=1), "max": sh.max(axis=1),
                         "raw": raw})


def impval():
    """Predictor-group importance on the validation year 2023 for RF, XGBoost,
    TST and TFT (importance_val.py and run_classic.py),
    the 2024 test-year values for comparison, and Spearman rank agreement
    between models (2023) and between 2023 and 2024 (each model)."""
    rows, agr = [], []
    for res, leads in [("daily", [7, 14, 28]), ("hourly", [168])]:
        for L in leads:
            share = {}
            for split in ["val", "test"]:
                for m in ["rf", "xgb", "tst", "tft"]:
                    t = _imp_one(res, m, L, split)
                    if t is None:
                        continue
                    share[(m, split)] = t["mean"]
                    rk = t["mean"].rank(ascending=False, method="min")
                    for g in IMP_GROUPS:
                        rows.append({"resolution": res, "lead": L, "split": split, "model": m,
                                     "group": g, "share": t.loc[g, "mean"], "share_min": t.loc[g, "min"],
                                     "share_max": t.loc[g, "max"], "rmse_increase": t.loc[g, "raw"],
                                     "rank": int(rk[g])})
            ms = [m for m in ["rf", "xgb", "tst", "tft"] if (m, "val") in share]
            for i, a in enumerate(ms):
                for b in ms[i + 1:]:
                    agr.append({"resolution": res, "lead": L, "comparison": f"{a} vs {b}, 2023",
                                "spearman": stats.spearmanr(share[(a, "val")], share[(b, "val")])[0]})
            for m in ms:
                if (m, "test") in share:
                    agr.append({"resolution": res, "lead": L, "comparison": f"{m}: 2023 vs 2024",
                                "spearman": stats.spearmanr(share[(m, "val")], share[(m, "test")])[0]})
    t = save(pd.DataFrame(rows), "importance_val")
    a = save(pd.DataFrame(agr), "importance_val_agreement")
    print("== group share of importance, validation year 2023 (rank)")
    v = t[t["split"] == "val"].copy()
    v["cell"] = v.apply(lambda r: f"{r['share']:.2f} ({int(r['rank'])})", axis=1)
    print(v.pivot_table(index=["resolution", "lead", "group"], columns="model", values="cell",
                        aggfunc="first").to_string())
    print("\n== Spearman rank agreement (6 groups)")
    print(a.pivot_table(index="comparison", columns=["resolution", "lead"], values="spearman").round(2).to_string())


PARTS = {"severity": severity, "river": river, "vif": vif, "tftimp": tftimp, "logit": logit,
         "onset": onset, "seeds": seeds, "neff": neff, "qc": qc, "costloss": costloss,
         "costloss_season": lambda: costloss(True),
         "agree": agree, "impval": impval}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(PARTS):
        print(f"\n################ {name}")
        PARTS[name]()
