"""
Build the hourly and daily analysis files from the raw 15-min buoy records.

Preprocessing rules:
- Gap-filling climatology and QC thresholds use only PREP_REFERENCE_YEARS
  (2019-2022), so no later year enters the filled values.
- QC is applied to observed values before gap filling.
- Short gaps are interpolated, long gaps get climatology.
- Every filled value is flagged (0 observed, 1 interpolated, 2 climatology),
  so filled targets can be excluded from training and scoring.
- The daily +/-1 h window stays inside the calendar day.
"""
import numpy as np
import pandas as pd
import gsw

import config as C

VARS = ["T", "S", "DO", "pressure"]


# ------------------------------------------------------------------
# Raw buoy data
# ------------------------------------------------------------------
def read_raw(path):
    df = pd.read_csv(path, usecols=["time", "pressure", "T", "S", "DO"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates("time", keep="first")
    return df.set_index("time")


def hourly_means(df15, index):
    """Hourly mean of the 15-min values, labelled by the start of the hour."""
    g = df15[VARS].resample("1h")
    mean = g.mean().reindex(index)
    count = g.count().reindex(index).fillna(0).astype(int)
    return mean, count


def qc_observed(mean, ref_mask):
    """Reject outliers among observed hourly values. Returns cleaned frame and
    a boolean frame of rejected values."""
    out = mean.copy()
    rejected = pd.DataFrame(False, index=mean.index, columns=mean.columns)
    for v in C.QC_DELTA_VARS:
        d = out[v].diff()   # NaN unless both hours observed
        thr = np.nanpercentile(np.abs(d[ref_mask]), C.QC_DELTA_PERCENTILE)
        bad = d.abs() > thr
        rejected[v] |= bad
        out.loc[bad, v] = np.nan
    bad_s = out["S"] < C.QC_SALINITY_MIN
    rejected["S"] |= bad_s
    out.loc[bad_s, "S"] = np.nan
    return out, rejected


def _climatology_table(series, ref_mask):
    """Mean by (month, day, hour) over reference years, with fallbacks."""
    s = series[ref_mask].dropna()
    key = pd.MultiIndex.from_arrays([s.index.month, s.index.day, s.index.hour])
    mdh = s.groupby(key).mean()
    # fallback: day-of-year window +/-3 days, same hour
    doy = s.index.dayofyear
    by_doy_hour = s.groupby([doy, s.index.hour]).mean()
    return mdh, by_doy_hour


def fill_gaps(clean, ref_mask):
    """Fill NaNs: short runs by time interpolation, long runs by climatology.
    Returns filled frame and integer flag frame (0/1/2)."""
    filled = clean.copy()
    flag = pd.DataFrame(0, index=clean.index, columns=clean.columns, dtype=np.int8)
    for v in clean.columns:
        s = clean[v]
        isna = s.isna()
        if not isna.any():
            continue
        run_id = (isna != isna.shift()).cumsum()
        run_len = isna.groupby(run_id).transform("size")
        short = isna & (run_len <= C.INTERP_MAX_HOURS)
        long_ = isna & ~short

        interp = s.interpolate(method="time", limit_area="inside")
        filled.loc[short, v] = interp[short]
        flag.loc[short & filled[v].notna(), v] = 1

        mdh, by_doy_hour = _climatology_table(s, ref_mask)
        idx = s.index[long_]
        vals = pd.Series(np.nan, index=idx)
        if len(idx):
            key = list(zip(idx.month, idx.day, idx.hour))
            vals[:] = mdh.reindex(key).to_numpy()
            miss = vals.isna()
            if miss.any():
                doy = idx.dayofyear[miss.to_numpy()]
                hr = idx.hour[miss.to_numpy()]
                fb = []
                for d, h in zip(doy, hr):
                    win = [((d - 1 + k) % 366) + 1 for k in range(-3, 4)]
                    cand = by_doy_hour.reindex([(w, h) for w in win]).dropna()
                    fb.append(cand.mean() if len(cand) else np.nan)
                vals[miss] = fb
        filled.loc[long_, v] = vals.to_numpy()
        flag.loc[long_ & filled[v].notna(), v] = 2

        # anything still missing (record edges): nearest value, flagged 2
        rest = filled[v].isna()
        if rest.any():
            filled[v] = filled[v].ffill().bfill()
            flag.loc[rest, v] = 2
    return filled, flag


def build_depth(path, index, ref_mask, suffix):
    df15 = read_raw(path)
    mean, count = hourly_means(df15, index)
    clean, rejected = qc_observed(mean, ref_mask)
    filled, flag = fill_gaps(clean, ref_mask)
    report = pd.DataFrame({
        "missing_hours": mean.isna().sum(),
        "qc_rejected": rejected.sum(),
        "interpolated": (flag == 1).sum(),
        "climatology": (flag == 2).sum(),
    })
    report.index = [f"{v}_{suffix}" for v in report.index]
    filled.columns = [f"{v}_{suffix}" for v in filled.columns]
    flag.columns = [f"{v}_{suffix}_flag" for v in flag.columns]
    return pd.concat([filled, flag], axis=1), report


# ------------------------------------------------------------------
# Hourly master file
# ------------------------------------------------------------------
def julian_terms(t):
    jd = t.dayofyear + t.hour / 24.0
    return np.sin(2 * np.pi * jd / 365.25), np.cos(2 * np.pi * jd / 365.25)


def build_hourly():
    btm_start = read_raw(C.RAW_BTM).index.min().floor("1h")
    index = pd.date_range(btm_start, pd.Timestamp(C.END_TIME, tz="UTC"), freq="1h",
                          name="time")
    ref_mask = index.year.isin(C.PREP_REFERENCE_YEARS)

    btm, rep_b = build_depth(C.RAW_BTM, index, ref_mask, "B")
    sfc, rep_s = build_depth(C.RAW_SFC, index, ref_mask, "S")
    df = pd.concat([sfc, btm], axis=1)

    # density (sigma-0, TEOS-10)
    for d in ["S", "B"]:
        sa = gsw.SA_from_SP(df[f"S_{d}"], df[f"pressure_{d}"], C.LON, C.LAT)
        ct = gsw.CT_from_t(sa, df[f"T_{d}"], df[f"pressure_{d}"])
        df[f"rho_{d}"] = gsw.density.rho(sa, ct, 0) - 1000.0
    df["DT"] = df["T_S"] - df["T_B"]
    df["DS"] = df["S_B"] - df["S_S"]
    df["Drho"] = df["rho_B"] - df["rho_S"]
    df["Julian_Sin"], df["Julian_Cos"] = julian_terms(df.index)

    # external drivers
    drv = pd.read_csv(C.DRIVERS_FILE,
                      usecols=["time", "tide", "WL", "wind_speed", "wind_dir",
                               "u_wind", "v_wind"])
    drv["time"] = pd.to_datetime(drv["time"], utc=True)
    drv = drv.drop_duplicates("time").set_index("time").reindex(index)
    df = df.join(drv)
    df = df.join(tide_features(df["tide"]))

    riv = pd.read_csv(C.RIVER_FILE, usecols=["time", "discharge"])
    riv["time"] = pd.to_datetime(riv["time"]).dt.tz_localize("UTC")
    riv = riv.drop_duplicates("time").set_index("time")["discharge"]
    riv = riv.reindex(pd.date_range(riv.index.min(), index.max(), freq="1h"))
    riv = riv.interpolate(limit_area="inside")
    for lag in sorted(set(C.RIVER_LAG_SENSITIVITY + [C.RIVER_LAG_HOURS])):
        df[f"Conn_R_lag{lag}"] = riv.reindex(index - pd.Timedelta(hours=lag)).to_numpy()
    df["Conn_R"] = df[f"Conn_R_lag{C.RIVER_LAG_HOURS}"]

    df[C.TARGET] = df["DO_B"]
    df["target_filled"] = df["DO_B_flag"] == 2

    # drop the leading partial day so the first row is 00:00
    first_full_day = df.index[df.index.hour == 0][0]
    df = df.loc[first_full_day:]
    return df, pd.concat([rep_s, rep_b])


def tide_features(tide):
    """Other forms of the tide predictor, from the
    hourly predicted Kings Point tide.

    tide_m2amp, tide_m2sin, tide_m2cos: least-squares fit of
      h = a + A cos(w t - phi), w = 2 pi / M2 period, over a centred window of
      TIDE_FIT_HOURS hours. A is the semidiurnal envelope (spring-neap and
      perigean cycles); sin/cos are the tidal stage w t - phi at the hour.
    tide_local: predicted tide at New Rochelle (subordinate of Kings Point):
      the Kings Point series LOCAL_TIDE_SHIFT_MIN minutes ahead, scaled by
      LOCAL_TIDE_RATIO."""
    t = ((tide.index - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(hours=1)).to_numpy()
    wt = 2 * np.pi / C.M2_PERIOD_HOURS * t
    X = pd.DataFrame({"h": tide.to_numpy(), "c": np.cos(wt), "s": np.sin(wt)}, index=tide.index)
    X["hc"], X["hs"] = X.h * X.c, X.h * X.s
    X["cc"], X["ss"], X["cs"] = X.c * X.c, X.s * X.s, X.c * X.s
    # partial windows (at least one M2 cycle) only at the ends of the record
    m = X.rolling(C.TIDE_FIT_HOURS, center=True, min_periods=C.TIDE_FIT_HOURS // 2 + 1).mean()
    # normal equations of the centred regression h - mean(h) on c - mean(c), s - mean(s)
    scc, sss, scs = m.cc - m.c ** 2, m.ss - m.s ** 2, m.cs - m.c * m.s
    shc, shs = m.hc - m.h * m.c, m.hs - m.h * m.s
    det = scc * sss - scs ** 2
    a = (shc * sss - shs * scs) / det          # coefficient of cos(w t)
    b = (shs * scc - shc * scs) / det          # coefficient of sin(w t)
    amp, phi = np.hypot(a, b), np.arctan2(b, a)
    stage = wt - phi.to_numpy()
    out = pd.DataFrame({"tide_m2amp": amp, "tide_m2sin": np.sin(stage),
                        "tide_m2cos": np.cos(stage)}, index=tide.index)
    f = C.LOCAL_TIDE_SHIFT_MIN / 60.0
    ahead = tide.shift(-1).fillna(tide)
    out["tide_local"] = C.LOCAL_TIDE_RATIO * (tide + f * (ahead - tide))
    return out


# ------------------------------------------------------------------
# Daily file
# ------------------------------------------------------------------
BUOY_COLS = ["T_S", "S_S", "DO_S", "T_B", "S_B", "DO_B", "rho_S", "rho_B",
             "DT", "DS", "Drho", "pressure_S", "pressure_B"]
DRIVER_COLS = ["tide", "WL", "wind_speed", "u_wind", "v_wind", "Conn_R"] + \
    [f"Conn_R_lag{l}" for l in C.RIVER_LAG_SENSITIVITY]


def build_daily(hourly):
    h = hourly.copy()
    h["date"] = h.index.floor("D")
    rows = []
    for date, g in h.groupby("date"):
        if len(g) < 24:
            continue
        p = int(np.argmin(g["DO_B"].to_numpy()))
        w = g.iloc[max(p - 1, 0):min(p + 2, len(g))]
        row = {"time": date + pd.Timedelta(hours=12), "min_hour": g.index[p].hour}
        for c in BUOY_COLS + DRIVER_COLS:
            row[c] = w[c].mean()
        for c in ["wind_speed", "u_wind", "v_wind", "Conn_R", "tide", "WL"] + \
                [f"Conn_R_lag{l}" for l in C.RIVER_LAG_SENSITIVITY]:
            row[f"{c}_dmean"] = g[c].mean()
        row["tide_range"] = g["tide"].max() - g["tide"].min()
        # semidiurnal envelope of the day, the tidal
        # stage at 00 UTC (timing of high water) and the local tidal range
        row["tide_m2amp"] = g["tide_m2amp"].mean()
        row["tide_m2sin"] = g["tide_m2sin"].iloc[0]
        row["tide_m2cos"] = g["tide_m2cos"].iloc[0]
        row["tide_local_range"] = g["tide_local"].max() - g["tide_local"].min()
        row["window_clim_hours"] = int((w["DO_B_flag"] == 2).sum())
        row["day_clim_fraction"] = float((g["DO_B_flag"] == 2).mean())
        row["day_interp_fraction"] = float((g["DO_B_flag"] == 1).mean())
        rows.append(row)
    d = pd.DataFrame(rows).set_index("time")
    d["Julian_Sin"], d["Julian_Cos"] = julian_terms(d.index)
    d[C.TARGET] = d["DO_B"]
    d["target_filled"] = (d["window_clim_hours"] > 0) | \
                         (d["day_clim_fraction"] > C.DAILY_MAX_CLIM_FRACTION)
    return d


def load(resolution):
    """Read a built file with a regular UTC DatetimeIndex."""
    f = C.DATA_DIR / f"{resolution}.csv.gz"
    df = pd.read_csv(f, parse_dates=["time"], index_col="time")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    step = pd.Timedelta(hours=1) if resolution == "hourly" else pd.Timedelta(days=1)
    full = pd.date_range(df.index.min(), df.index.max(), freq=step, name="time")
    if len(full) != len(df):
        raise ValueError(f"{resolution} file is not on a regular grid")
    return df
