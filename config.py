"""
Settings for the bottom dissolved-oxygen forecasting and evaluation pipeline
(Execution Rocks, western Long Island Sound).

Every run script reads this file. Change settings here, not inside the scripts,
so that one file records what was run.
"""
from pathlib import Path

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "data" / "input"
RAW_BTM = INPUT_DIR / "EXRX_WQ_BTM.csv"        # 15-min bottom sensor
RAW_SFC = INPUT_DIR / "EXRX_WQ_SFC.csv"        # 15-min surface sensor
# Hourly Kings Point tide prediction, observed water level and wind
DRIVERS_FILE = INPUT_DIR / "tide_wind_hourly.csv"
RIVER_FILE = INPUT_DIR / "river_discharge_hourly.csv"   # USGS 01184000

DATA_DIR = ROOT / "data"
PRED_DIR = ROOT / "preds"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
LOG_DIR = ROOT / "logs"

LAT, LON = 40.8833, -73.7283                   # EXRX, used for TEOS-10 density

# ------------------------------------------------------------------
# Record and splits
# ------------------------------------------------------------------
END_TIME = "2025-12-31 23:00"

# Each fold: training, validation and test years, all by TARGET year.
# "main" tests 2024. "fwd2025" is a forward test on 2025.
FOLDS = {
    "main":    {"train": [2019, 2020, 2021, 2022], "val": 2023, "test": 2024},
    "fwd2025": {"train": [2019, 2020, 2021, 2022, 2023], "val": 2024, "test": 2025},
}

# Leave-one-year-out cross-validation over 2019-2023. Test folds cv2020 ...
# cv2023; 2019 is never a test year because the record starts on 2019-07-01
# (half a year), but it is used for training. Each fold trains on the other
# years of 2019-2023 plus 2024; 2025 is in no training set. Settings (tree
# hyperparameters, ridge alpha, climatology window) come from the main fold,
# which was tuned on 2023; cv2023 instead uses settings tuned on 2022 (fold
# tune2022), so that no fold uses settings chosen on its own test year.
CV_YEARS = [2019, 2020, 2021, 2022, 2023]   # pool of years for the folds
CV_TEST_YEARS = [2020, 2021, 2022, 2023]
CV_EXTRA_TRAIN_YEARS = [2024]
FOLDS["tune2022"] = {"train": [2019, 2020, 2021], "val": 2022, "test": 2023}
SETTINGS_FOLD = {"cv2023": "tune2022"}   # fold -> fold whose tuned settings it uses (default main)
TUNING_FOLDS = ["main"] + sorted(set(SETTINGS_FOLD.values()))

# Years whose data define the gap-filling climatology and QC thresholds.
# Must contain no evaluation year of the main fold.
PREP_REFERENCE_YEARS = [2019, 2020, 2021, 2022]

# ------------------------------------------------------------------
# Preprocessing
# ------------------------------------------------------------------
QC_DELTA_VARS = ["T", "DO"]       # hourly-change outlier test
QC_DELTA_PERCENTILE = 99.0         # of |hourly change| in reference years
QC_SALINITY_MIN = 21.0             # practical salinity below this is rejected
INTERP_MAX_HOURS = 3               # gaps up to this length: linear interpolation
                                   # longer gaps: training-year climatology

RIVER_LAG_HOURS = 3118             # lag of the river discharge predictor
RIVER_LAG_SENSITIVITY = [0, 720, 2160, 3118]

# Daily target day (UTC). A daily target counts as gap-filled if any hour
# in the +/-1 h window around the minimum was filled from climatology, or
# if more than this fraction of the day's bottom-DO hours was.
DAILY_MAX_CLIM_FRACTION = 0.5

# ------------------------------------------------------------------
# Predictors (identical for every learned model)
# ------------------------------------------------------------------
TARGET = "Bottom_DO"

FEATURES = {
    "hourly": {
        "all": ["DO_B", "T_S", "rho_S", "DT", "Drho",
                "u_wind", "v_wind", "tide", "Conn_R",
                "Julian_Sin", "Julian_Cos"],
        "memory_season": ["DO_B", "Julian_Sin", "Julian_Cos"],
        "no_river": ["DO_B", "T_S", "rho_S", "DT", "Drho",
                     "u_wind", "v_wind", "tide",
                     "Julian_Sin", "Julian_Cos"],
    },
    "daily": {
        # Buoy variables are taken at the daily low-oxygen window (target
        # definition). Wind and river are daily means. Tide is the daily range
        # of the predicted tide (spring-neap), which is known in advance.
        "all": ["DO_B", "T_S", "rho_S", "DT", "Drho",
                "u_wind_dmean", "v_wind_dmean", "tide_range", "Conn_R_dmean",
                "Julian_Sin", "Julian_Cos"],
        "memory_season": ["DO_B", "Julian_Sin", "Julian_Cos"],
        "no_river": ["DO_B", "T_S", "rho_S", "DT", "Drho",
                     "u_wind_dmean", "v_wind_dmean", "tide_range",
                     "Julian_Sin", "Julian_Cos"],
        # all variables at the low-oxygen window
        "all_atmin": ["DO_B", "T_S", "rho_S", "DT", "Drho",
                      "u_wind", "v_wind", "tide_range", "Conn_R",
                      "Julian_Sin", "Julian_Cos"],
    },
}
# River-lag sensitivity: "all" with another lag
for _lag in [0, 720, 2160]:
    FEATURES["hourly"][f"river_lag{_lag}"] = [
        f"Conn_R_lag{_lag}" if c == "Conn_R" else c for c in FEATURES["hourly"]["all"]]
    FEATURES["daily"][f"river_lag{_lag}"] = [
        f"Conn_R_lag{_lag}_dmean" if c == "Conn_R_dmean" else c
        for c in FEATURES["daily"]["all"]]

# One stratification measure instead of four. Drho is rho_B - rho_S with
# sigma-0 (TEOS-10), i.e. the surface-bottom difference in potential density;
# with fixed sensor depths it is proportional to N^2.
FEATURES["hourly"]["one_strat"] = ["DO_B", "Drho", "u_wind", "v_wind", "tide", "Conn_R",
                                   "Julian_Sin", "Julian_Cos"]
FEATURES["daily"]["one_strat"] = ["DO_B", "Drho", "u_wind_dmean", "v_wind_dmean",
                                  "tide_range", "Conn_R_dmean", "Julian_Sin", "Julian_Cos"]
# Same, but surface temperature kept (it is the predictor most correlated with
# DO_B after DO_B itself): T_S plus one stratification measure (Drho).
for _res in ["hourly", "daily"]:
    FEATURES[_res]["ts_strat"] = [c for c in FEATURES[_res]["all"] if c not in ("rho_S", "DT")]

# Other forms of the tide predictor (src/data.py).
# tide_m2: running 25-h harmonic fit of one semidiurnal (M2-frequency) wave to
#   the predicted Kings Point tide: amplitude (the semidiurnal envelope, i.e.
#   the spring-neap and perigean cycles) and phase as sin/cos (hourly: tidal
#   stage at the hour; daily: stage at 00 UTC, i.e. the time of high water).
# tide_local: the predicted tide at New Rochelle (NOAA 8518490, 4.6 km from the
#   buoy), a subordinate station of Kings Point: high and low water 16-18 min
#   earlier, heights x1.01 (high) and x0.93 (low). The buoy's own "bottom"
#   pressure hangs at a fixed depth below the buoy and does not see the tide.
M2_PERIOD_HOURS = 12.4206012
TIDE_FIT_HOURS = 25
LOCAL_TIDE_SHIFT_MIN = 17          # New Rochelle tide is 17 min earlier
LOCAL_TIDE_RATIO = 0.97            # mean of the high- and low-water ratios
FEATURES["hourly"]["tide_m2"] = [c for c in FEATURES["hourly"]["all"] if c != "tide"] + \
    ["tide_m2amp", "tide_m2sin", "tide_m2cos"]
FEATURES["hourly"]["tide_local"] = ["tide_local" if c == "tide" else c
                                    for c in FEATURES["hourly"]["all"]]
FEATURES["daily"]["tide_m2"] = [c for c in FEATURES["daily"]["all"] if c != "tide_range"] + \
    ["tide_m2amp", "tide_m2sin", "tide_m2cos"]
FEATURES["daily"]["tide_local"] = ["tide_local_range" if c == "tide_range" else c
                                   for c in FEATURES["daily"]["all"]]

# Inputs whose future values are known at issue time (TFT decoder only).
KNOWN_FUTURE = {
    "hourly": ["Julian_Sin", "Julian_Cos", "tide"],        # NOAA harmonic prediction
    "daily": ["Julian_Sin", "Julian_Cos", "tide_range"],   # range of that prediction
}

# Extra lag features for the "+lags" tree variant
TREE_LAGS = {"hourly": [6, 12, 24, 72, 168], "daily": [1, 2, 3, 7, 14, 28]}
TREE_ROLL = {"hourly": [24, 168], "daily": [7, 28]}   # trailing means

# ------------------------------------------------------------------
# Forecast leads (steps of the resolution)
# ------------------------------------------------------------------
LEADS = {
    "hourly": [24, 48, 72, 96, 120, 144, 168],
    "daily": list(range(1, 29)),
}
HEADLINE_LEADS = {"hourly": [168], "daily": [7, 14, 28]}
TUNE_LEADS = {"hourly": [168], "daily": [7, 14, 28]}   # other leads reuse nearest

# ------------------------------------------------------------------
# Baselines
# ------------------------------------------------------------------
# Climatology: plain day-of-year mean of the training years, no smoothing
# (it uses the same years as the models).
CLIM_WINDOWS = [1]                                 # days, centred
RIDGE_LAGS = {"hourly": [0, 1, 2, 3, 6, 12, 24, 72],
              "daily": [0, 1, 2, 3, 7, 14, 28]}
RIDGE_ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]

# ------------------------------------------------------------------
# Tree models
# ------------------------------------------------------------------
RF_GRID = {
    "hourly": {"n_estimators": [300, 500], "max_depth": [10, 15],
               "min_samples_split": [10, 15, 20], "min_samples_leaf": [15, 20],
               "max_features": [1.0, "sqrt"]},
    "daily": {"n_estimators": [100, 300], "max_depth": [10, 15],
              "min_samples_split": [5, 8, 10], "min_samples_leaf": [15, 20],
              "max_features": [1.0, "sqrt"]},
}
XGB_GRID = {"max_depth": [3, 5, 7], "learning_rate": [0.03, 0.05],
            "min_child_weight": [3, 5], "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0], "reg_alpha": [0.0, 0.1],
            "reg_lambda": [1.0, 5.0]}
# Tuning budget: the trees try 40 settings drawn at random from the grids
# above, as many as the TST/TFT random search (seeds there are repeats, not
# extra settings).
TREE_N_SETTINGS = 40
TREE_SEARCH_SEED = 0
XGB_N_ESTIMATORS = 500
XGB_EARLY_STOP = 50
# XGBoost threads (fewer than all cores, so that parallel jobs do not wait on each other).
XGB_N_JOBS = 8

# ------------------------------------------------------------------
# Neural models. The values below are the defaults; the settings chosen by the
# hyperparameter search (TUNED, further down) replace them per lead.
# ------------------------------------------------------------------
SEEDS = [0, 1, 2, 3, 42]   # TST and TFT; trees use seed 0

TST = {
    "daily": {"bs": 32, "d_model": 32, "n_heads": 2, "d_ff": 64, "dropout": 0.2,
              "n_layers": 2, "epochs": 500, "patience": 20, "min_delta": 1e-3,
              "wd": 0.01,
              "lookback": {7: 5, 14: 2, 28: 2},
              "lr": {7: 7.5e-3, 14: 7.5e-3, 28: 7.5e-4}},
    "hourly": {"bs": 128, "d_model": 128, "n_heads": 8, "d_ff": 256, "dropout": 0.2,
               "n_layers": 2, "epochs": 500, "patience": 20, "min_delta": 1e-3,
               "wd": 0.01,
               "lookback": {168: 336},
               "lr": {168: 5e-3}},
}

TFT = {
    "daily": {"bs": 32, "hidden_size": 128, "attention_head_size": 4, "dropout": 0.2,
              "lstm_layers": 2, "hidden_continuous_size": 64, "weight_decay": 1e-4,
              "max_epochs": 500, "patience": 15, "min_delta": 1e-3, "grad_clip": 0.1,
              # prediction length H -> encoder length and learning rate
              "encoder": {7: 14, 14: 72, 28: 84},
              "lr": {7: 7e-3, 14: 7.5e-4, 28: 9.5e-4}},
    "hourly": {"bs": 64, "hidden_size": 128, "attention_head_size": 4, "dropout": 0.2,
               "lstm_layers": 2, "hidden_continuous_size": 64, "weight_decay": 1e-4,
               # patience counts validation checks: 20 = 5 epochs at 4 checks per epoch
               "max_epochs": 30, "patience": 20, "min_delta": 1e-3, "grad_clip": 0.1,
               "encoder": {168: 504},
               "lr": {168: 5e-4}},
}
# "quantile" trains on quantile loss and uses the median as the point
# forecast; "mae" trains on the absolute error.
TFT_LOSS = "quantile"
TFT_QUANTILES = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
ACCELERATOR = "gpu"   # or "cpu"
# TFT target scaling: "auto" (pytorch-forecasting default: per-window scaling
# when the encoder is longer than 20 steps, one scaling otherwise) or "global"
# (one standardisation fitted on the training years, whatever the encoder).
TFT_TARGET_NORMALIZER = "global"
# Reproducible TFT on the GPU (Lightning deterministic=True, which raises on
# any non-deterministic GPU operation). The only such operation is the
# backward pass of F.interpolate inside pytorch-forecasting; with True,
# neural.matrix_interpolation() computes the same linear interpolation as a
# matrix product. "warn" = non-reproducible behaviour.
TFT_DETERMINISTIC = True
# Average of the weights over about this many epochs (None = off); validation,
# early stopping and the final model use the averaged weights. Without it the
# validation loss jumps about 4% between epochs, so early stopping picks a
# lucky epoch; with it the loss is smooth and rises after about 3 epochs.
TFT_EMA_EPOCHS = 1.0
# Validation runs per training epoch; early-stopping patience counts these.
# An hourly epoch is about 30,000 overlapping windows, so hourly validates
# 4 times per epoch; patience 20 checks = 5 epochs, at most 30 epochs.
TFT_VAL_CHECKS = {"daily": 1, "hourly": 4}

# Random hyperparameter search for TST and TFT (run_hpsearch.py). n_configs
# random configurations per model and lead, each with stage1_seeds; the choice
# is the lowest mean validation RMSE (2023) over those three seeds. The chosen
# settings are then run with all of SEEDS and scored on the test year. Stage 2
# (rerunning the `top` configurations with more seeds) is off: top = 0. The
# lookback (TST) / encoder (TFT) is at most lookback_max_ratio x the lead.
# Fixed in the search: dropout, weight decay, TST d_ff = 2 x d_model and
# heads = max(2, d_model // 16), TFT attention heads 4, hidden_continuous =
# hidden // 2 (at least 8), gradient clipping, TFT target scaling and weight
# averaging. The learning rate is drawn log-uniformly between the two "lr"
# bounds (rounded to 2 significant digits); the other settings are drawn from
# their lists.
HP_SEARCH = {
    "n_configs": 40,
    "stage1_seeds": [0, 1, 42],
    "top": 0,
    "sample_seed": 2026,
    "lookback_max_ratio": 4,
    "space": {
        "daily": {
            "lookback": [2, 4, 7, 14, 28, 56, 84, 112],
            "bs": [16, 32, 64],
            "lr": [1e-4, 1e-2],                           # drawn log-uniformly in this range
            "size": [16, 32, 64, 128],                    # TST d_model / TFT hidden size
            "layers": {"tst": [1, 2, 3], "tft": [1, 2]},  # TST encoder / TFT LSTM layers
        },
        "hourly": {
            "lookback": [24, 48, 96, 168, 336, 504, 672],
            "bs": [16, 32],
            "lr": [1e-4, 1e-2],                           # drawn log-uniformly in this range
            "size": [16, 32, 64, 128],
            "layers": {"tst": [1, 2, 3], "tft": [1, 2]},
        },
    },
}
HP_SEARCH_DIR = ROOT / "hpsearch"   # hpsearch/<resolution>/<model>/H<lead>/c<id>/

# Settings chosen by the search (lowest mean validation RMSE on 2023 over seeds
# 0, 1 and 42; results/<res>/hpsearch/<model>_choice.csv). Per lead they
# replace the values in TST / TFT above (neural.settings); leads in between
# (the TST lead-time curve) take the nearest tuned lead. Derived as in the
# search: TST d_ff = 2 x d_model and n_heads = max(2, d_model // 16); TFT
# hidden_continuous_size = max(8, hidden_size // 2). The search itself sets
# USE_TUNED = False.
USE_TUNED = True
TUNED = {
    "tst": {"daily": {
        7:  {"lookback": 4,  "bs": 32, "lr": 0.0025, "d_model": 16, "d_ff": 32, "n_heads": 2,
             "n_layers": 3},
        14: {"lookback": 7,  "bs": 32, "lr": 0.0014, "d_model": 16, "d_ff": 32, "n_heads": 2,
             "n_layers": 2},
        28: {"lookback": 28, "bs": 32, "lr": 0.0012, "d_model": 16, "d_ff": 32, "n_heads": 2,
             "n_layers": 1}},
        "hourly": {
        168: {"lookback": 24, "bs": 32, "lr": 0.00096, "d_model": 16, "d_ff": 32, "n_heads": 2,
              "n_layers": 3}}},
    "tft": {"daily": {
        7:  {"encoder": 7,  "bs": 16, "lr": 0.003, "hidden_size": 64,
             "hidden_continuous_size": 32, "lstm_layers": 1},
        14: {"encoder": 56, "bs": 16, "lr": 0.0017, "hidden_size": 128,
             "hidden_continuous_size": 64, "lstm_layers": 1},
        28: {"encoder": 14, "bs": 16, "lr": 0.0092, "hidden_size": 128,
             "hidden_continuous_size": 64, "lstm_layers": 1}},
        "hourly": {
        168: {"encoder": 48, "bs": 32, "lr": 0.0024, "hidden_size": 128,
              "hidden_continuous_size": 64, "lstm_layers": 2}}},
}
# Settings chosen on 2022 alone (fold tune2022: train 2019-2021, validate 2022;
# lowest mean validation RMSE over seeds 0, 1 and 42, the same 40 random
# configurations as the main search). Used by fold tune2022 and by the fold
# that tests 2023 (SETTINGS_FOLD), as the trees do, so that 2023 never picks
# the settings used to forecast 2023. Daily only: there is no hourly search on
# 2022, so hourly cv2023 is not run for TST/TFT.
TUNED_T22 = {
    "tst": {"daily": {
        7:  {"lookback": 2, "bs": 32, "lr": 0.0069, "d_model": 16, "d_ff": 32, "n_heads": 2,
             "n_layers": 1},
        14: {"lookback": 2, "bs": 64, "lr": 0.0027, "d_model": 32, "d_ff": 64, "n_heads": 2,
             "n_layers": 2},
        28: {"lookback": 7, "bs": 64, "lr": 0.0016, "d_model": 16, "d_ff": 32, "n_heads": 2,
             "n_layers": 3}}},
    "tft": {"daily": {
        7:  {"encoder": 2,  "bs": 16, "lr": 0.00036, "hidden_size": 16,
             "hidden_continuous_size": 8, "lstm_layers": 1},
        14: {"encoder": 28, "bs": 16, "lr": 0.0029, "hidden_size": 32,
             "hidden_continuous_size": 16, "lstm_layers": 1},
        28: {"encoder": 84, "bs": 64, "lr": 0.00041, "hidden_size": 128,
             "hidden_continuous_size": 64, "lstm_layers": 1}}},
}

# ------------------------------------------------------------------
# Scoring
# ------------------------------------------------------------------
THRESHOLDS = [2.0, 3.0, 4.0]       # mg/L, event = DO below threshold
TRANSITION_THRESHOLD = 3.0
PERIODS = {"Full": list(range(1, 13)), "JFM": [1, 2, 3], "AMJ": [4, 5, 6],
           "JAS": [7, 8, 9], "OND": [10, 11, 12]}
N_BOOT = 5000
BOOT_SEED = 0
MIN_BLOCK = {"hourly": 24, "daily": 7}   # block = max(lead, this)
EPISODE_MIN_RUN = {"daily": 2, "hourly": 24}   # shorter hypoxic runs are flickers
EPISODE_MERGE_GAP = {"daily": 2, "hourly": 24}  # shorter oxygenated gaps are merged
EPISODE_MATCH_WINDOW = {"daily": 14, "hourly": 14 * 24}
STATE_SPACE_NULL_REPS = 200
