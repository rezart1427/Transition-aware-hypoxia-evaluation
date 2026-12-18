"""
Further analyses computed from the saved data, predictions and tuning files;
no model is fitted here. Output: results/analyses/.

  python analyses_extra.py rfgrid valvar tftq resjas

  rfgrid  how many different RF models the 40 drawn settings give
  valvar  validation-year (2023) RMSE of each RF/XGBoost predictor variant
  tftq    TFT quantiles: coverage of the central intervals and P(DO < thr)
          read directly from the quantiles
  resjas  P(DO < thr) with validation residuals of Jul-Sep targets only,
          next to the whole-year residuals of the main method: Brier score
          and its test against the climatology. The economic value with these
          residuals: analyses.py costloss_season
  epidef  observed episodes with the two orders of the episode rules
  matchwin onsets caught with a matching window of 3, 7 and 14 days
  transmae Jul-Sep MAE on transition targets and on the other targets
  cases   observed and 28-d forecasts on the days of the August 2024 recovery
          and the September 2025 episode
  tftseq  TFT trained for each daily horizon against the steps of the TFT
          trained for 28 days, RMSE on the same target dates
  filled  gap-filled values and excluded targets by year
  targets number of training, validation and test targets
  cvrank  rank of the forecasts by RMSE in each test year 2020 to 2025
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import analyses as RC
from src import data as D
from src import predtable as P
from src import scoring as SC

OUT = C.RESULTS_DIR / "analyses"
PAR = C.RESULTS_DIR / "params"
FOLDS = ["main", "fwd2025"]
YEAR = {"main": 2024, "fwd2025": 2025}
HEAD = [("daily", [7, 14, 28]), ("hourly", [168])]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def save(t, name):
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"{name}.csv", index=False)
    return t


# ------------------------------------------------------------------
def rfgrid():
    """min_samples_split never binds: a split needs 2 x min_samples_leaf
    samples (30 or 40), more than every min_samples_split in the grid. Models
    can differ only in the other four settings."""
    eff = ["n_estimators", "max_depth", "min_samples_leaf", "max_features"]
    rows = []
    for res, leads in HEAD:
        g = C.RF_GRID[res]
        possible = int(np.prod([len(g[k]) for k in eff]))
        for L in leads:
            t = pd.read_csv(PAR / f"{res}__rf__all__lead{L}.tuning.csv")
            binding = bool((t["min_samples_split"] > 2 * t["min_samples_leaf"]).any())
            rows.append({"resolution": res, "lead": L, "settings_drawn": len(t),
                         "grid_size": int(np.prod([len(v) for v in g.values()])),
                         "different_models_possible": possible,
                         "different_models_tried": len(t[eff].astype(str).drop_duplicates()),
                         "different_validation_scores": int(t.val_rmse.round(6).nunique()),
                         "min_samples_split_binding": binding,
                         "val_rmse_best": t.val_rmse.min(), "val_rmse_worst": t.val_rmse.max()})
    t = save(pd.DataFrame(rows), "rf_search_coverage")
    print("== RF search: settings drawn and different models")
    print(t.round(3).to_string(index=False))


# ------------------------------------------------------------------
def valvar():
    rows = []
    for res, leads in HEAD:
        for L in leads:
            for m in ["rf", "xgb"]:
                for f in sorted(PAR.glob(f"{res}__{m}__*__lead{L}.tuning.csv")):
                    v = f.name.split("__")[2]
                    rows.append({"resolution": res, "lead": L, "model": m, "variant": v,
                                 "val_rmse": pd.read_csv(f).val_rmse.min()})
    t = save(pd.DataFrame(rows), "validation_rmse_by_variant")
    w = t.pivot_table(index=["resolution", "lead", "model"], columns="variant", values="val_rmse")
    print("== Validation-year (2023) RMSE of the best setting, by predictor variant")
    print(w.round(3).to_string())


# ------------------------------------------------------------------
def quantile_probability(q, levels, thr):
    """P(Y < thr) from the forecast quantiles q (n x k, increasing levels):
    linear between quantiles; beyond the outer quantiles the last segment is
    continued and cut at 0 and 1."""
    q = np.sort(np.asarray(q, float), axis=1)       # remove quantile crossing
    lv = np.asarray(levels, float)
    out = np.empty(len(q))
    for i, row in enumerate(q):
        if thr <= row[0]:
            s = (lv[1] - lv[0]) / max(row[1] - row[0], 1e-6)
            out[i] = lv[0] - s * (row[0] - thr)
        elif thr >= row[-1]:
            s = (lv[-1] - lv[-2]) / max(row[-1] - row[-2], 1e-6)
            out[i] = lv[-1] + s * (thr - row[-1])
        else:
            out[i] = np.interp(thr, row, lv)
    return np.clip(out, 0, 1)


def tftq():
    QC = P.QUANTILE_COLS
    lv = C.TFT_QUANTILES
    cov, prob = [], []
    for res, leads in HEAD:
        df = D.load(res)
        for fold in FOLDS:
            p = SC.attach_truth(P.load(res, fold=fold, models=["tft"], variants=["all"]), df)
            p = p[(p["split"] == "test") & (p["seed"] >= 0)]
            q = p.groupby(["lead", "target_time"], as_index=False)[QC].mean()   # mean of the seeds
            for L in leads:
                for thr in [3.0, 2.0]:
                    wt, probs = RC.jas_probs(res, fold, L, thr)                 # same dates as probability.csv
                    m = wt[["target_time", "y_obs"]].merge(q[q["lead"] == L], on="target_time")
                    if len(m) != len(wt):
                        raise ValueError(f"TFT quantiles missing for {res} {fold} lead {L}")
                    o = (m["y_obs"].to_numpy() < thr).astype(float)
                    pq = quantile_probability(m[QC].to_numpy(), lv, thr)
                    allp = dict(probs, **{"tft:quantiles": pq})
                    block = max(L, C.MIN_BLOCK[res])
                    boot = {k: b ** 2 for k, b in SC.boot_rmse(o, allp, block).items()}
                    for k in ["climatology:ref", "tft:all", "tft:quantiles"]:
                        s, _ = SC.probability_scores(o.astype(bool), allp[k])
                        r = {"resolution": res, "year": YEAR[fold], "lead": L, "threshold": thr,
                             "key": k, "n": len(o), "events": int(o.sum()), **s}
                        if k != "climatology:ref":
                            d = boot[k] - boot["climatology:ref"]
                            r["brier_minus_clim"] = s["brier"] - float(np.mean((allp["climatology:ref"] - o) ** 2))
                            r["lo"], r["hi"] = np.percentile(d, [2.5, 97.5])
                        prob.append(r)
                # coverage on the common test dates of the headline tables
                _, wide, _, _ = RC.tables(res, fold)
                w = wide[wide["lead"] == L][["target_time", "y_obs"]].merge(
                    q[q["lead"] == L], on="target_time")
                for per in ["Full", "JAS"]:
                    x = w[SC.months(w["target_time"]).isin(C.PERIODS[per])]
                    y = x["y_obs"].to_numpy()
                    r = {"resolution": res, "year": YEAR[fold], "lead": L, "period": per, "n": len(x)}
                    for lo, hi, nom in [("q05", "q95", 90), ("q10", "q90", 80), ("q25", "q75", 50)]:
                        r[f"cover_{nom}"] = float(np.mean((y >= x[lo]) & (y <= x[hi])))
                    r["below_q05"] = float(np.mean(y < x["q05"]))
                    r["above_q95"] = float(np.mean(y > x["q95"]))
                    r["width_90"] = float(np.mean(x["q95"] - x["q05"]))
                    cov.append(r)
    c = save(pd.DataFrame(cov), "tft_quantile_coverage")
    t = save(pd.DataFrame(prob), "tft_quantile_probability")
    print("== TFT quantiles: share of observations inside the central intervals (nominal 0.90, 0.80, 0.50)")
    print(c.round(3).to_string(index=False))
    print("== P(DO < thr), Jul-Sep targets: residual-based (tft:all) and directly from the quantiles")
    print(t.round(3).to_string(index=False))


# ------------------------------------------------------------------
def resjas():
    """P(DO < thr) on Jul-Sep targets with the validation residuals of the whole
    year (the main method) and of Jul-Sep targets only (sensitivity
    analysis). Brier score, difference from the climatology probability of the
    same residual set with the block-bootstrap interval of run_scoring, AUC.
    The economic value with Jul-Sep residuals is analyses.py costloss_season."""
    rows = []
    ref = "climatology:ref"
    for res, leads in HEAD:
        for fold in FOLDS:
            _, wide, vwide, keys = RC.tables(res, fold)
            for L in leads:
                wv = vwide[vwide["lead"] == L]
                wvj = wv[SC.months(wv["target_time"]).isin(C.PERIODS["JAS"])]
                block = max(L, C.MIN_BLOCK[res])
                for thr in [3.0, 2.0]:
                    for lab, season, v in [("year", False, wv), ("jas", True, wvj)]:
                        wt, probs = RC.jas_probs(res, fold, L, thr, season)
                        o = (wt["y_obs"].to_numpy() < thr).astype(float)
                        boot = {k: b ** 2 for k, b in SC.boot_rmse(o, probs, block).items()}
                        for k, pk in probs.items():
                            s, _ = SC.probability_scores(o.astype(bool), pk)
                            r = {"resolution": res, "year": YEAR[fold], "lead": L, "threshold": thr,
                                 "key": k, "residuals": lab, "n_residuals": int(v[k].notna().sum()),
                                 "n": len(o), "events": int(o.sum()), **s}
                            if k != ref:
                                d = boot[k] - boot[ref]
                                r["brier_minus_clim"] = s["brier"] - float(np.mean((probs[ref] - o) ** 2))
                                r["lo"], r["hi"] = np.percentile(d, [2.5, 97.5])
                            rows.append(r)
    t = save(pd.DataFrame(rows), "probability_season_residuals")
    print("== P(DO < thr), Jul-Sep targets: whole-year (year) vs Jul-Sep (jas) validation residuals")
    print(t.round(3).to_string(index=False))


# ------------------------------------------------------------------
def _episode_onsets(t, hyp, res, order="merge_first"):
    """Episodes with the two orders of the rules. merge_first: the main
    definition (SC.episodes: gaps shorter than MERGE_GAP are merged, then
    spells shorter than MIN_RUN are dropped). duration_first: runs shorter
    than MIN_RUN are dropped first, then the remaining runs are merged."""
    if order == "merge_first":
        return SC.episodes(t, hyp, res)
    grid, x, known = SC.on_grid(t, hyp, res)
    gap, mr = C.EPISODE_MERGE_GAP[res], C.EPISODE_MIN_RUN[res]
    out = []
    for a, b in SC._runs(x):
        if b - a < mr:
            continue
        if out and a - out[-1][1] < gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def epidef():
    """Observed episodes below 3 mg/L with the two orders of the rules
    (sensitivity of the episode definition)."""
    rows = []
    for res, leads in HEAD:
        L = leads[0]
        for fold in FOLDS:
            _, wide, _, _ = RC.tables(res, fold)
            w = wide[wide["lead"] == L].sort_values("target_time")
            hyp = w["y_obs"].to_numpy() < C.TRANSITION_THRESHOLD
            _, x, _ = SC.on_grid(w["target_time"], hyp, res)
            rows.append({"resolution": res, "year": YEAR[fold],
                         "runs_below_3": len(SC._runs(x)),
                         "episodes_merge_first": len(_episode_onsets(w["target_time"], hyp, res)),
                         "episodes_duration_first": len(_episode_onsets(w["target_time"], hyp, res,
                                                                        "duration_first"))})
    t = save(pd.DataFrame(rows), "episode_definition")
    print("== Observed episodes below 3 mg/L: rules applied in the two orders")
    print(t.to_string(index=False))


def matchwin():
    """Onsets caught with a matching window of 3, 7 and 14 days, the two
    test years pooled (sensitivity of the window)."""
    rows = []
    for res, leads in HEAD:
        for L in leads:
            for win in [3, 7, 14]:
                tot = {}
                for fold in FOLDS:
                    _, wide, _, keys = RC.tables(res, fold)
                    w = wide[wide["lead"] == L].sort_values("target_time")
                    o = [e[0] for e in SC.episodes(w["target_time"],
                                                   w["y_obs"].to_numpy() < C.TRANSITION_THRESHOLD, res)
                         if not e[2]]
                    for k in SC.keys_at(wide, keys, L):
                        f = [e[0] for e in SC.episodes(w["target_time"],
                                                       w[k].to_numpy() < C.TRANSITION_THRESHOLD, res)
                             if not e[2]]
                        hit, _, false = SC.match_events(o, f, pd.Timedelta(days=win))
                        a = tot.setdefault(k, [0, 0, 0])
                        a[0] += len(hit); a[1] += len(o); a[2] += len(false)
                for k, a in tot.items():
                    rows.append({"resolution": res, "lead": L, "window_days": win, "key": k,
                                 "hits": a[0], "n_observed": a[1], "false": a[2]})
    t = save(pd.DataFrame(rows), "onset_match_window")
    print("== Onsets caught (hits / observed, false) by matching window, 2024 + 2025")
    t["cell"] = t.hits.astype(str) + "/" + t.n_observed.astype(str) + " (" + t["false"].astype(str) + ")"
    print(t.pivot_table(index=["resolution", "lead", "window_days"], columns="key", values="cell",
                        aggfunc="first").to_string())


def transmae():
    """Jul-Sep MAE on targets where the observed state at 3 mg/L changes
    between issue and target, and on the other targets. Descriptive only:
    the classes use the observed target DO (not a replacement of the null
    test)."""
    rows = []
    for res, leads in HEAD:
        for fold in FOLDS:
            _, wide, _, keys = RC.tables(res, fold)
            for L in leads:
                w = wide[wide["lead"] == L]
                w = w[SC.months(w["target_time"]).isin(C.PERIODS["JAS"])]
                thr = C.TRANSITION_THRESHOLD
                tr = ((w["do_issue"] < thr) != (w["y_obs"] < thr)).to_numpy()
                ch = np.abs(w["y_obs"] - w["do_issue"]).to_numpy()
                for k in SC.keys_at(wide, keys, L):
                    e = np.abs(w[k] - w["y_obs"]).to_numpy()
                    rows.append({"resolution": res, "year": YEAR[fold], "lead": L, "key": k,
                                 "n_transition": int(tr.sum()), "n_other": int((~tr).sum()),
                                 "change_transition": float(ch[tr].mean()),
                                 "change_other": float(ch[~tr].mean()),
                                 "mae_transition": float(e[tr].mean()),
                                 "mae_other": float(e[~tr].mean())})
    t = save(pd.DataFrame(rows), "transition_mae")
    print("== Jul-Sep MAE (mg/L) on transition targets and on the other targets")
    print(t.round(2).to_string(index=False))
    print("cases with higher MAE on transition targets:", int((t.mae_transition > t.mae_other).sum()), "of", len(t))


CASES = [("main", "2024-08-08", "2024-08-12"), ("fwd2025", "2025-09-03", "2025-09-10")]


def cases():
    """Observed and forecast daily DO at 28 d on the target days of the two
    cases discussed with the episode table: the 2-day recovery of August 2024
    and the 2-day episode of September 2025 (no new score, values only)."""
    rows, L = [], 28
    for fold, a, b in CASES:
        _, wide, _, keys = RC.tables("daily", fold)
        w = wide[wide["lead"] == L].sort_values("target_time")
        day = w["target_time"].dt.strftime("%Y-%m-%d")
        ks = SC.keys_at(wide, keys, L)
        for x, d in zip(w[(day >= a) & (day <= b)].to_dict("records"), day[(day >= a) & (day <= b)]):
            rows.append({"year": YEAR[fold], "lead": L, "target_day": d, "y_obs": x["y_obs"],
                         **{k.replace(":", "__"): x[k] for k in ks}})
        # how the hypoxic days of the second observed episode are classified
        ep = SC.episodes(w["target_time"].to_numpy(), (w["y_obs"] < C.TRANSITION_THRESHOLD).to_numpy(), "daily")
        s = w[(w["target_time"] >= ep[-1][0]) & (w["target_time"] < ep[-1][1])]
        h = s[s["y_obs"] < C.TRANSITION_THRESHOLD]
        print(YEAR[fold], "last observed episode", str(ep[-1][0])[:10], "to", str(ep[-1][1])[:10],
              "| hypoxic days", len(h), "| forecast below 3 on them:",
              {k: int((h[k] < C.TRANSITION_THRESHOLD).sum()) for k in ks if k.endswith((":ref", ":all", ":memory"))})
    t = save(pd.DataFrame(rows), "episode_cases")
    print("== observed and 28-d forecasts (mg/L) on the target days of the two cases")
    print(t.round(2).to_string(index=False))


# ------------------------------------------------------------------
def tftseq():
    """TFT trained for each daily horizon against the matching step of the one
    TFT trained for 28 days: RMSE of the mean forecast of the initializations
    on the same target dates, with the paired block-bootstrap interval of the
    difference and the Diebold-Mariano test."""
    df = D.load("daily")
    rows = []
    for fold in FOLDS:
        p = SC.add_seed_ensembles(SC.attach_truth(
            P.load("daily", fold=fold, models=["tft", "tft-seq"], variants=["all"]), df))
        wide = SC.common_set(p, ["tft:all", "tft-seq:all"], "test")
        for per in ["Full", "JAS"]:
            for L in C.HEADLINE_LEADS["daily"]:
                w = wide[wide["lead"] == L].sort_values("target_time")
                w = w[SC.months(w["target_time"]).isin(C.PERIODS[per])]
                y, a, b = w["y_obs"].to_numpy(), w["tft:all"].to_numpy(), w["tft-seq:all"].to_numpy()
                bt = SC.boot_rmse(y, {"a": a, "b": b}, max(L, C.MIN_BLOCK["daily"]))
                lo, hi = np.percentile(bt["b"] - bt["a"], [2.5, 97.5])
                _, pv = SC.dm_test(y, b, a, L)
                ra, rb = SC.rmse(y, a), SC.rmse(y, b)
                rows.append({"year": YEAR[fold], "period": per, "lead": L, "n": len(y),
                             "RMSE_direct": ra, "RMSE_step_of_28d": rb, "diff": rb - ra,
                             "diff_lo": lo, "diff_hi": hi, "significant": bool(lo > 0 or hi < 0),
                             "dm_p": pv})
    t = save(pd.DataFrame(rows), "tft_direct_vs_sequence")
    print("== TFT per horizon against the steps of the 28-d TFT (positive diff: the 28-d model is worse)")
    print(t.round(3).to_string(index=False))


def filled():
    """Gap filling by year: daily targets and excluded daily targets, hourly
    bottom DO observed, interpolated and filled from the climatology, excluded
    hourly targets, and the hours filled from the climatology in the other
    series."""
    other = ["T_S", "S_S", "pressure_S", "T_B", "S_B", "pressure_B"]
    d = pd.read_csv(C.DATA_DIR / "daily.csv.gz", usecols=["time", "Bottom_DO", "target_filled"])
    h = pd.read_csv(C.DATA_DIR / "hourly.csv.gz",
                    usecols=["time", "DO_B_flag", "target_filled"] + [f"{v}_flag" for v in other])
    d["year"] = pd.to_datetime(d.time).dt.year
    h["year"] = pd.to_datetime(h.time).dt.year
    rows = []
    for y in sorted(h["year"].unique()):
        dd, hh = d[d.year == y], h[h.year == y]
        rows.append({"year": y, "daily_targets": int(dd.Bottom_DO.notna().sum()),
                     "daily_targets_filled": int(dd.target_filled.sum()),
                     "hourly_DO_observed": int((hh.DO_B_flag == 0).sum()),
                     "hourly_DO_interpolated": int((hh.DO_B_flag == 1).sum()),
                     "hourly_DO_climatology": int((hh.DO_B_flag == 2).sum()),
                     "hourly_targets_filled": int(hh.target_filled.sum()),
                     **{f"{v}_climatology": int((hh[f"{v}_flag"] == 2).sum()) for v in other}})
    t = save(pd.DataFrame(rows), "filled_values_by_year")
    print("== gap filling by year")
    print(t.to_string(index=False))


def targets():
    """Training, validation and test targets of the two test years, from the
    stored predictions of RF, XGBoost and Ridge AR (targets filled from the
    climatology are not counted)."""
    rows = []
    for fold in FOLDS:
        for res, leads in HEAD:
            df = pd.read_csv(C.DATA_DIR / f"{res}.csv.gz", usecols=["time", "target_filled"],
                             parse_dates=["time"]).set_index("time")
            for lead in leads:
                r = {"year": YEAR[fold], "resolution": res, "lead": lead}
                for key in ["rf__all", "xgb__all", "ridge__memory"]:
                    p = pd.read_csv(C.PRED_DIR / res / fold / f"{key}__seed0__lead{lead}.csv.gz",
                                    parse_dates=["target_time"])
                    fl = df["target_filled"].reindex(pd.DatetimeIndex(p["target_time"])).to_numpy()
                    n = p[~fl.astype(bool)].groupby("split").size().to_dict()
                    for s in ["train", "val", "test"]:
                        r[f"{key.split('__')[0]}_{s}"] = int(n.get(s, 0))
                rows.append(r)
    t = save(pd.DataFrame(rows), "target_counts")
    print("== number of training, validation and test targets")
    print(t.to_string(index=False))


def cvrank():
    """Rank of the forecasts by RMSE (1 = lowest) in each test year 2020 to
    2025 at the selected horizons, from the tables of run_scoring.py."""
    keys = ["climatology:ref", "persistence:ref", "ridge:memory", "rf:all", "xgb:all", "tst:all", "tft:all"]
    rows = []
    for res, leads in HEAD:
        parts = [pd.read_csv(C.RESULTS_DIR / res / "cv" / "continuous_by_year.csv").rename(
            columns={"test_year": "year"})]
        for fold in FOLDS:
            parts.append(pd.read_csv(C.RESULTS_DIR / res / fold / "continuous.csv").assign(year=YEAR[fold]))
        a = pd.concat(parts, ignore_index=True)
        a = a[a.key.isin(keys) & a.lead.isin(leads)]
        for per in ["Full", "JAS"]:
            for L in leads:
                for y in sorted(a.year.unique()):
                    x = a[(a.year == y) & (a.lead == L) & (a.period == per)].set_index("key").RMSE
                    for k, r in x.rank(method="min").astype(int).items():
                        rows.append({"resolution": res, "period": per, "lead": L, "year": int(y),
                                     "key": k, "RMSE": x[k], "rank": int(r)})
    t = save(pd.DataFrame(rows), "cv_rank_by_year")
    print("== rank by RMSE in each test year (1 = lowest)")
    print(t.pivot_table(index=["resolution", "period", "lead", "key"], columns="year", values="rank")
          .to_string(float_format=lambda v: f"{v:.0f}"))


PARTS = {"rfgrid": rfgrid, "valvar": valvar, "tftq": tftq, "resjas": resjas,
         "epidef": epidef, "matchwin": matchwin, "transmae": transmae, "cases": cases,
         "tftseq": tftseq, "filled": filled, "targets": targets, "cvrank": cvrank}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(PARTS):
        print(f"\n######## {name}")
        PARTS[name]()
