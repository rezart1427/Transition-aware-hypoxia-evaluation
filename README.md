# Transition-aware evaluation of coastal hypoxia forecasts

Code for the manuscript

Badpa, R., Hamann, H. F., Lwiza, K. M. M. Transition-aware evaluation reveals
state-dependent predictability of coastal hypoxia forecasts.

The version used in the manuscript (v1.0.1) is archived at Zenodo,
https://doi.org/10.5281/zenodo.25430292.

The code builds the analysis data for the Execution Rocks buoy (EXRX) in western
Long Island Sound, trains the forecast models of bottom dissolved oxygen, and
scores them. Forecasts are daily at leads of 1 to 28 days and hourly at leads of
24 to 168 hours. The test years are 2024 and 2025.

## Models

| Name in the code | Model |
|---|---|
| `persistence`, `climatology` | reference forecasts |
| `ridge` | regularized autoregressive baseline (Ridge AR) |
| `rf`, `xgb` | random forest and XGBoost |
| `tst` | encoder-only Transformer (tsai TSTPlus) |
| `tft` | Temporal Fusion Transformer (PyTorch Forecasting) |

## Requirements

Python 3.10. The package versions of the two computing environments used for
the manuscript are listed in `environment/`. The tree models and the reference
forecasts run on CPUs. TST and TFT need a GPU.

## Input data

Four files are expected in `data/input/`. Their sources, columns, units and
preparation are described in `data/input/README.md`.

| File | Content |
|---|---|
| `EXRX_WQ_BTM.csv` | 15-min bottom sensor record (temperature, salinity, DO, pressure) |
| `EXRX_WQ_SFC.csv` | 15-min surface sensor record |
| `tide_wind_hourly.csv` | hourly predicted tide, water level and wind at Kings Point |
| `river_discharge_hourly.csv` | hourly Connecticut River discharge at Thompsonville |

## Files

| File | Purpose |
|---|---|
| `config.py` | every setting: paths, folds, predictors, leads, grids, model settings, scoring options |
| `run_data.py`, `src/data.py` | quality control, gap filling with flags, density, predictors, daily target |
| `src/samples.py` | forecast samples on one time axis, split by target year |
| `src/baselines.py` | persistence, climatology, Ridge AR |
| `src/trees.py`, `run_classic.py` | reference forecasts, RF and XGBoost, permutation importance |
| `src/neural.py`, `run_neural.py` | TST and TFT |
| `run_hpsearch.py` | random hyperparameter search for TST and TFT |
| `src/predtable.py` | prediction files, one per run |
| `src/scoring.py`, `run_scoring.py` | all verification, from the prediction files only |
| `importance_val.py` | predictor importance of TST and TFT from the saved models |
| `analyses.py`, `analyses_extra.py`, `state_null_overall.py` | analyses of the supplementary tables, from the saved data and predictions |
| `fig_2_skill.py` to `fig_5_value.py` | Figures 2 to 5 |
| `fig_supplementary.py` | Supplementary Figures S1 to S5 |
| `fig_style.py` | figure style shared by all figure scripts |
| `slurm_example.sh` | example Slurm job for the GPU runs |

## Folds

| Fold | Training | Validation | Test |
|---|---|---|---|
| `main` | 2019 to 2022 | 2023 | 2024 |
| `fwd2025` | 2019 to 2023 | 2024 | 2025 |
| `cv2020` to `cv2023` | the other years of 2019 to 2023, plus 2024 | none | the withheld year |
| `tune2022` | 2019 to 2021 | 2022 | gives the settings of `cv2023` |

Samples are assigned to a split by the year of their target. A training or
validation sample is dropped when its input window or its target touches the
test year. Folds without a validation year use the settings and the number of
training epochs of the `main` fold. `cv2023` uses those of `tune2022`, so that
2023 never selects the settings used to forecast 2023.

## Run order

All commands are run from this folder. `config.py` already holds the selected
settings of TST and TFT (`TUNED`, `TUNED_T22`), so step 2 is needed only to
repeat the hyperparameter search.

### Daily product

```bash
# 0. analysis data from the four input files
python run_data.py

# 1. reference forecasts, Ridge AR, RF and XGBoost
python run_classic.py --resolution daily --folds main fwd2025 --leads all --variants all memory_season
python run_classic.py --resolution daily --folds tune2022 cv --leads headline --variants all memory_season
python run_classic.py --resolution daily --folds main --leads headline --models rf xgb \
    --variants all+known no_river all+lags all_atmin river_lag0 river_lag720 river_lag2160
python run_classic.py --resolution daily --folds main fwd2025 --leads headline --models rf xgb \
    --variants one_strat ts_strat tide_m2 tide_local

# 2. hyperparameter search of TST and TFT (40 configurations, 3 initializations each)
for m in tst tft; do
  python run_hpsearch.py --model $m --resolution daily --stage 1
  python run_hpsearch.py --model $m --resolution daily --summary
  python run_hpsearch.py --model $m --resolution daily --stage 1 --fold tune2022
  python run_hpsearch.py --model $m --resolution daily --summary --select-folds tune2022
done

# 3. TST and TFT with the selected settings, 5 initializations
python run_neural.py --model tst --resolution daily --folds main fwd2025 --leads all
python run_neural.py --model tft --resolution daily --folds main fwd2025
python run_neural.py --model tst --resolution daily --folds tune2022 cv
python run_neural.py --model tft --resolution daily --folds tune2022 cv
python run_neural.py --model tst --resolution daily --folds main fwd2025 --variants memory_season
python run_neural.py --model tft --resolution daily --folds main fwd2025 --variants memory_season

# 4. scoring
python run_scoring.py --resolution daily --fold main
python run_scoring.py --resolution daily --fold fwd2025
python run_scoring.py --resolution daily --fold cv

# 5. predictor importance of TST and TFT from the saved models
python importance_val.py --resolution daily
python importance_val.py --resolution daily --models tst --split test
```

### Hourly product

The hourly product differs in three points. The predictor set `all_atmin`
does not exist. No hourly search is run on the 2022 validation year, so TST
and TFT are not run for the fold that tests 2023 and the folds are named one
by one (`--folds cv` would stop at `cv2023`). RF and XGBoost select their
settings inside each fold and cover all four cross-validation years.

```bash
# 1. reference forecasts, Ridge AR, RF and XGBoost
python run_classic.py --resolution hourly --folds main fwd2025 --leads all --variants all memory_season
python run_classic.py --resolution hourly --folds tune2022 cv --leads headline --variants all memory_season
python run_classic.py --resolution hourly --folds main --leads headline --models rf xgb \
    --variants all+known no_river all+lags river_lag0 river_lag720 river_lag2160
python run_classic.py --resolution hourly --folds main fwd2025 --leads headline --models rf xgb \
    --variants one_strat ts_strat tide_m2 tide_local

# 2. hyperparameter search of TST and TFT
for m in tst tft; do
  python run_hpsearch.py --model $m --resolution hourly --stage 1
  python run_hpsearch.py --model $m --resolution hourly --summary
done

# 3. TST and TFT with the selected settings, 5 initializations
python run_neural.py --model tst --resolution hourly --folds main fwd2025 --leads all
python run_neural.py --model tft --resolution hourly --folds main fwd2025
python run_neural.py --model tst --resolution hourly --folds cv2020 cv2021 cv2022
python run_neural.py --model tft --resolution hourly --folds cv2020 cv2021 cv2022
python run_neural.py --model tst --resolution hourly --folds main fwd2025 --variants memory_season
python run_neural.py --model tft --resolution hourly --folds main fwd2025 --variants memory_season

# 4. scoring
python run_scoring.py --resolution hourly --fold main
python run_scoring.py --resolution hourly --fold fwd2025
python run_scoring.py --resolution hourly --fold cv

# 5. predictor importance of TST and TFT from the saved models
python importance_val.py --resolution hourly
python importance_val.py --resolution hourly --models tst --split test
```

### Analyses and figures

These steps need the predictions and score tables of both products.

```bash
python analyses.py
python analyses_extra.py
python state_null_overall.py

python fig_2_skill.py
python fig_3_events_transitions.py
python fig_4_state_space.py
python fig_5_value.py
python fig_supplementary.py
```

### Notes on the runs

- The search writes the selected settings to
  `results/<resolution>/hpsearch/<model>_choice.csv` and, for the 2022
  validation year, `<model>_choice_tune2022.csv`. These are the values of
  `config.TUNED` and `config.TUNED_T22`.
- A search can be split over queues that run side by side with
  `--queue i --n-queues k`. `slurm_example.sh` shows a Slurm job array for the
  final hourly runs.
- Folds without a validation year reuse the number of training epochs of
  their settings fold, so `main` and `tune2022` are run before the
  cross-validation folds. `run_neural.py` orders the folds this way.
- `--skip-existing` continues an interrupted run of `run_neural.py`.
- The full set of runs takes many GPU hours. The hourly search is the
  largest part.

### Short test

The commands below run one horizon and one initialization in a few minutes
on one GPU and check that the installation works.

```bash
python run_data.py
python run_classic.py --resolution daily --folds main --leads 7 --variants all
python run_hpsearch.py --model tst --resolution daily --leads 7 --stage 1 --limit 2
python run_neural.py --model tst --resolution daily --folds main --leads 7 --seeds 0
python run_neural.py --model tft --resolution daily --folds main --leads 7 --seeds 0
python run_scoring.py --resolution daily --fold main --leads headline
```

## Outputs

| Folder | Content |
|---|---|
| `data/` | `hourly.csv.gz`, `daily.csv.gz`, preprocessing report |
| `preds/<resolution>/<fold>/` | one prediction file per model, predictor set, initialization and lead |
| `models/` | saved TST and TFT models |
| `results/params/` | tuned settings and early-stopping epochs |
| `results/<resolution>/<fold>/` | score tables |
| `results/importance/` | predictor importance |
| `results/analyses/` | additional analyses |
| `results/<resolution>/hpsearch/` | summary and choice of the hyperparameter search |
| `hpsearch/` | runs of the hyperparameter search |
| `results/figures/`, `results/supp_figs/` | figures |

Score tables in `results/<resolution>/<fold>/`

- `continuous.csv`. RMSE, MAE, bias and R2 by lead and season, with 95% block-bootstrap intervals, skill relative to persistence and climatology, and Diebold-Mariano tests.
- `pairwise.csv`. RMSE differences between models with paired bootstrap intervals.
- `events.csv`. Detection of DO below 2, 3 and 4 mg/L.
- `transitions.csv`. Onset given an oxygenated issue state and reoxygenation given a hypoxic issue state.
- `episodes.csv`, `observed_episodes.csv`. Hypoxic episodes, matched onsets and ends, timing errors.
- `statespace__*.csv`. Accuracy of the target state by DO at issue and DO change, with a null forecast.
- `probability.csv`, `reliability.csv`. Probability forecasts, Brier score, AUC and reliability.
- `seeds.csv`. Scores of each initialization of TST and TFT.

## Computing environments

The daily TST and TFT models, the hourly TST models at leads shorter than 168 h
and the hourly cross-validation models were trained on a workstation with one
NVIDIA RTX A6000 GPU (PyTorch 2.5.1). The hourly hyperparameter search, the
hourly models at 168 h for 2024 and 2025, and the TST and TFT models with
bottom DO and the seasonal terms only were trained on NVIDIA RTX PRO 6000
Blackwell GPUs of the Empire AI Alpha cluster (PyTorch 2.7.1). TFT training is
deterministic for a given initialization on one machine. Results differ
slightly between machines and library versions.

## Authors

Reza Badpa, Hendrik F. Hamann, Kamazima M. M. Lwiza

School of Marine, Atmospheric, and Sustainability Sciences, Stony Brook University

## License

MIT License, see `LICENSE`.
