"""
TST (tsai TSTPlus) and TFT (pytorch-forecasting) on the common samples.

Design
- Same predictors as the tree models (config.FEATURES), same target-year
  splits and purge, same test targets (windows may start in the previous year).
- Targets filled from climatology get no weight in fitting or early stopping.
- TFT: time_idx is only the index, never an input. Known-future inputs are
  config.KNOWN_FUTURE (season and predicted tide). Quantile loss; the median
  is the point forecast and the quantiles are stored.
- TFT test predictions cover every test-year target at every lead.
- Several seeds; folds without a validation year train for the number of
  epochs that early stopping chose on their settings fold (same seed).
"""
import copy
import json
import os
import random
import time
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np
import pandas as pd
import torch

import config as C
from . import predtable as P
from . import samples as S

warnings.filterwarnings("ignore")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def epoch_file(model, resolution, variant, lead, seed, fold):
    """Early-stopping epoch of one run. Folds without a validation year read
    the file of their settings fold."""
    d = C.RESULTS_DIR / "params"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{resolution}__{model}__{variant}__lead{lead}__seed{seed}__{fold}__epochs.json"


def epoch_from_checkpoint(path):
    """1-based epoch at which a Lightning checkpoint (best val_loss) was saved."""
    return int(torch.load(path, map_location="cpu", weights_only=False)["epoch"]) + 1


def nearest(d, lead):
    """Setting for the nearest tuned lead (dict keyed by lead)."""
    k = min(d, key=lambda x: (abs(x - lead), x))
    return d[k]


def settings_fold(fold):
    """Fold whose tuned settings and early-stopping epochs a fold uses:
    tune2022 for itself and for the folds that test 2023 (config.SETTINGS_FOLD),
    the main fold for every other fold."""
    return "tune2022" if fold == "tune2022" else C.SETTINGS_FOLD.get(fold, "main")


def settings(model, resolution, lead, fold="main"):
    """Settings of one model, resolution and lead: config.TST / config.TFT
    with the hyperparameter-search choice for that lead (config.TUNED) on
    top. The hyperparameter search sets config.USE_TUNED = False and uses its
    own values. Folds that use tune2022 (settings_fold) take config.TUNED_T22,
    the choice on 2022 alone, so that 2023 is never used to pick their settings."""
    cfg = copy.deepcopy((C.TST if model == "tst" else C.TFT)[resolution])
    tuned_set = C.TUNED
    if settings_fold(fold) == "tune2022":
        tuned_set = C.TUNED_T22
        if C.USE_TUNED and resolution not in tuned_set.get(model, {}):
            raise RuntimeError(f"no {model} {resolution} settings tuned on 2022 "
                               f"(config.TUNED_T22); fold {fold} cannot run")
    by_lead = tuned_set.get(model, {}).get(resolution, {}) if C.USE_TUNED else {}
    tuned = nearest(by_lead, lead) if by_lead else None   # leads between: nearest tuned lead
    for k, v in (tuned or {}).items():
        cfg[k] = {lead: v} if k in ("lookback", "encoder", "lr") else v
    return cfg


def standardize(df, cols, train_years):
    m = df.index.year.isin(train_years)
    mu, sd = S.scaler_fit(df.loc[m], cols)
    out = df.copy()
    out[cols] = (df[cols] - mu) / sd
    return out


# ------------------------------------------------------------------
# TST
# ------------------------------------------------------------------
def run_tst(df, resolution, fold, lead, variant, seed, log=print):
    from fastai.callback.core import Callback, CancelFitException
    from fastai.callback.tracker import EarlyStoppingCallback, SaveModelCallback
    from fastai.learner import Learner
    from fastai.losses import MSELossFlat
    from tsai.data.core import get_ts_dl, get_ts_dls
    from tsai.data.preprocessing import TSRegression
    from tsai.models.TSTPlus import TSTPlus

    cfg = settings("tst", resolution, lead, fold)
    L = nearest(cfg["lookback"], lead)
    lr = nearest(cfg["lr"], lead)
    feats = list(C.FEATURES[resolution][variant])
    train_years, val_year, _ = S.fold_years(fold)

    z = standardize(df, feats, train_years)
    X, meta = S.windows(z, feats, L, lead, fold, resolution)
    fit_ok = ~meta["target_filled"].to_numpy()
    tr = np.where((meta["split"] == "train").to_numpy() & fit_ok)[0]
    va = np.where((meta["split"] == "val").to_numpy() & fit_ok)[0]
    te = np.where((meta["split"] == "test").to_numpy())[0]
    y = meta["y"].to_numpy(np.float32)

    set_seed(seed)
    has_val = len(va) > 0
    if not has_val:
        # no validation year: tsai needs a validation index; one training window
        # is used only to satisfy the API, training stops at the stored epoch
        va_idx = tr[:1]
    else:
        va_idx = va
    Xall = np.concatenate([X[tr], X[va_idx]]).astype(np.float32)
    yall = np.concatenate([y[tr], y[va_idx]]).astype(np.float32)
    splits = (list(range(len(tr))), list(range(len(tr), len(Xall))))
    dls = get_ts_dls(Xall, yall, splits=splits, tfms=[None, TSRegression()],
                     bs=cfg["bs"], drop_last=False)
    model = TSTPlus(c_in=X.shape[1], c_out=1, seq_len=L, max_seq_len=L,
                    d_model=cfg["d_model"], n_heads=cfg["n_heads"], d_ff=cfg["d_ff"],
                    dropout=cfg["dropout"], n_layers=cfg["n_layers"])
    learn = Learner(dls, model, loss_func=MSELossFlat())
    if torch.cuda.is_available() and C.ACCELERATOR == "gpu":
        learn.model = learn.model.cuda()
        learn.dls.cuda()
    mdir = C.MODEL_DIR / resolution / fold / "tst"
    mdir.mkdir(parents=True, exist_ok=True)
    learn.model_dir = str(mdir)
    name = f"tst__{variant}__lead{lead}__seed{seed}"

    class StopAfter(Callback):
        def __init__(self, n):
            self.n = n

        def after_epoch(self):
            if self.epoch + 1 >= self.n:
                raise CancelFitException()

    t0 = time.time()
    with learn.no_bar(), learn.no_logging():
        if has_val:
            save = SaveModelCallback(monitor="valid_loss", fname=name, with_opt=False)
            stop = EarlyStoppingCallback(monitor="valid_loss", patience=cfg["patience"],
                                         min_delta=cfg["min_delta"])
            learn.fit_one_cycle(cfg["epochs"], lr_max=lr, pct_start=0.10, div=25,
                                div_final=1000, wd=cfg["wd"], cbs=[save, stop])
            learn.load(name, with_opt=False)
            vl = np.array([r[1] for r in learn.recorder.values])
            best_epoch = int(np.nanargmin(vl)) + 1
            epoch_file("tst", resolution, variant, lead, seed, fold).write_text(json.dumps(
                {"best_epoch": best_epoch, "fold": fold, "lookback": L, "lr": lr,
                 "best_val_mse": float(np.nanmin(vl))}))
        else:
            f = epoch_file("tst", resolution, variant, lead, seed, settings_fold(fold))
            best_epoch = json.loads(f.read_text())["best_epoch"]
            learn.fit_one_cycle(cfg["epochs"], lr_max=lr, pct_start=0.10, div=25,
                                div_final=1000, wd=cfg["wd"], cbs=[StopAfter(best_epoch)])
    log(f"tst {resolution} {fold} lead {lead} {variant} seed {seed}: "
        f"{best_epoch} epochs, L={L}, lr={lr:g} ({time.time() - t0:.0f}s)")

    learn.model.eval()
    out = []
    for split, idx in [("val", va), ("test", te)]:
        if not len(idx):
            continue
        dl = get_ts_dl(X[idx].astype(np.float32), y=y[idx], tfms=[None, TSRegression()],
                       bs=max(cfg["bs"], 256), drop_last=False, device=learn.dls.device)
        with learn.no_bar():
            p, _ = learn.get_preds(dl=dl)
        out.append(P.frame(meta.iloc[idx], p.squeeze(-1).cpu().numpy(), resolution, fold,
                           "tst", variant, seed, lead))
    return pd.concat(out, ignore_index=True)


def tst_permutation_importance(df, resolution, fold, lead, variant, seed, groups,
                               split="val", n_repeats=20, block=None, perm_seed=0):
    """Grouped permutation importance of a trained TST, the same test as
    trees.grouped_permutation_importance: increase in
    RMSE when the input windows of all channels of a predictor group are
    swapped between samples, in contiguous blocks of `block` samples. Loads
    the saved weights of the run (models/<res>/<fold>/tst/); trains and
    writes nothing. Also returns the RMSE of the reloaded model, to be
    checked against the stored predictions."""
    from tsai.models.TSTPlus import TSTPlus

    cfg = settings("tst", resolution, lead, fold)
    L = nearest(cfg["lookback"], lead)
    feats = list(C.FEATURES[resolution][variant])
    train_years, _, _ = S.fold_years(fold)
    z = standardize(df, feats, train_years)
    X, meta = S.windows(z, feats, L, lead, fold, resolution)
    m = ((meta["split"] == split) & ~meta["target_filled"]).to_numpy()
    X = X[m].astype(np.float32)
    y = meta["y"].to_numpy(np.float32)[m]
    device = torch.device("cuda" if (C.ACCELERATOR == "gpu" and torch.cuda.is_available()) else "cpu")
    model = TSTPlus(c_in=X.shape[1], c_out=1, seq_len=L, max_seq_len=L,
                    d_model=cfg["d_model"], n_heads=cfg["n_heads"], d_ff=cfg["d_ff"],
                    dropout=cfg["dropout"], n_layers=cfg["n_layers"])
    path = C.MODEL_DIR / resolution / fold / "tst" / f"tst__{variant}__lead{lead}__seed{seed}.pth"
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model", state) if isinstance(state, dict) else state)
    model = model.to(device).eval()

    def predict(Xa):
        out = []
        with torch.no_grad():
            for i in range(0, len(Xa), 1024):
                out.append(model(torch.from_numpy(Xa[i:i + 1024]).to(device)).squeeze(-1).cpu().numpy())
        return np.concatenate(out)

    rmse = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))
    base = rmse(predict(X))
    rng = np.random.default_rng(perm_seed)
    n = len(X)
    root = lambda c: c.split("_lag")[0].split("_mean")[0].replace("_target", "")
    rows = []
    for g, members in groups.items():
        j = [k for k, c in enumerate(feats) if c in members or root(c) in members]
        if not j:
            continue
        inc = []
        for _ in range(n_repeats):
            if block:
                starts = np.arange(0, n, block)
                order = rng.permutation(len(starts))
                perm = np.concatenate([np.arange(starts[k], min(starts[k] + block, n))
                                       for k in order])
            else:
                perm = rng.permutation(n)
            Xp = X.copy()
            Xp[:, j, :] = X[perm][:, j, :]
            inc.append(rmse(predict(Xp)) - base)
        rows.append({"group": g, "members": ",".join(feats[k] for k in j),
                     "rmse_increase_mean": float(np.mean(inc)),
                     "rmse_increase_sd": float(np.std(inc)), "base_rmse": base,
                     "seed": seed, "split": split, "n": n})
    return pd.DataFrame(rows).sort_values("rmse_increase_mean", ascending=False)


# ------------------------------------------------------------------
# TFT
# ------------------------------------------------------------------
def _tft_frame(df, resolution, variant):
    feats = list(C.FEATURES[resolution][variant])
    # known-future inputs only if the variant uses them (memory_season: season, no tide)
    known = [c for c in C.KNOWN_FUTURE[resolution] if c in df.columns and c in feats]
    unknown = [C.TARGET] + [c for c in feats if c not in known and c != "DO_B"]
    d = df[sorted(set(known + unknown))].copy()
    d["time"] = d.index
    d["time_idx"] = np.arange(len(d))
    d["w"] = np.where(df["target_filled"].to_numpy(), 0.0, 1.0)
    d["year"] = d.index.year
    return d.reset_index(drop=True), known, unknown


def _segments(d, years):
    """Rows of the given years, labelled by contiguous block."""
    m = d["year"].isin(years).to_numpy()
    sub = d[m].copy()
    brk = np.r_[0, (np.diff(sub["time_idx"].to_numpy()) != 1).cumsum()]
    sub["series"] = "s" + pd.Series(brk, index=sub.index).astype(str)
    return sub


def _decode(pred, dti, idx_to_time, quantiles):
    """Predictions (N, H, n_q) and decoder time indices (N, H) -> long frame
    of (issue, target, lead, preds)."""
    N, H = dti.shape
    lead = np.tile(np.arange(1, H + 1), N)
    t_idx = dti.reshape(-1)
    issue_idx = t_idx - lead
    out = pd.DataFrame({"lead": lead, "target_idx": t_idx, "issue_idx": issue_idx})
    if pred.ndim == 2:
        pred = pred[..., None]
    pred = pred.reshape(N * H, -1)
    if quantiles:
        mid = quantiles.index(0.5)
        out["y_pred"] = pred[:, mid]
        for j, c in enumerate(P.QUANTILE_COLS):
            out[c] = pred[:, j]
    else:
        out["y_pred"] = pred[:, 0]
    out["issue_time"] = idx_to_time.reindex(out["issue_idx"]).to_numpy()
    out["target_time"] = idx_to_time.reindex(out["target_idx"]).to_numpy()
    return out


def _interp_matrix(n_in, n_out):
    """Linear interpolation from n_in to n_out points (align_corners=True, as
    F.interpolate) written as an (n_out, n_in) matrix."""
    pos = torch.zeros(1, dtype=torch.float64) if n_out == 1 else \
        torch.arange(n_out, dtype=torch.float64) * (n_in - 1) / (n_out - 1)
    i0 = pos.floor().long().clamp(max=n_in - 1)
    i1 = (i0 + 1).clamp(max=n_in - 1)
    w = pos - i0.double()
    rows = torch.arange(n_out)
    m = torch.zeros(n_out, n_in, dtype=torch.float64)
    m[rows, i0] += 1 - w
    m[rows, i1] += w
    return m


def matrix_interpolation():
    """Make TFT training reproducible on the GPU. pytorch-forecasting resizes
    some layers with F.interpolate (linear, align_corners=True), whose CUDA
    backward adds with atomics in a random order, so same-seed GPU runs
    differed. The same linear map as a fixed matrix product gives the same
    values with a deterministic backward pass."""
    from pytorch_forecasting.models.temporal_fusion_transformer import sub_modules as SM
    cls = SM.TimeDistributedInterpolation
    if getattr(cls, "_matrix_interpolation", False):
        return
    cache = {}

    def interpolate(self, x):
        key = (x.size(-1), self.output_size, x.device, x.dtype)
        if key not in cache:
            cache[key] = _interp_matrix(x.size(-1), self.output_size).T.to(
                device=x.device, dtype=x.dtype).contiguous()
        upsampled = x @ cache[key]
        if self.trainable:
            upsampled = upsampled * self.gate(self.mask.unsqueeze(0)) * 2.0
        return upsampled

    cls.interpolate = interpolate
    cls._matrix_interpolation = True


def run_tft(df, resolution, fold, H, variant, seed, log=print, store_leads=None,
            reuse_checkpoint=False, importance_only=False):
    """Train (or reuse) one TFT and predict the validation and test years.
    Returns (frame, importance); importance has a column "split": "test"
    (windows whose decoder lies in the test year) and, with a validation
    year, "val". importance_only=True loads the
    saved checkpoint of the run, trains and writes nothing, and returns
    (None, importance)."""
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.data.encoders import GroupNormalizer, NaNLabelEncoder
    from pytorch_forecasting.metrics import MAE, QuantileLoss

    if C.TFT_DETERMINISTIC is True:
        matrix_interpolation()
    cfg = settings("tft", resolution, H, fold)
    enc = cfg["encoder"][H]
    lr = cfg["lr"][H]
    # Target scaling. pytorch-forecasting's "auto" scales each window by its own
    # encoder mean and spread when the encoder is longer than 20 steps, and uses
    # one scaling otherwise, so the encoder length would also change the target
    # scaling. "global" = one standardisation fitted on the training years.
    norm = C.TFT_TARGET_NORMALIZER
    target_normalizer = "auto" if norm == "auto" else GroupNormalizer(groups=[], transformation=None)
    train_years, val_year, test_year = S.fold_years(fold)
    d, known, unknown = _tft_frame(df, resolution, variant)
    idx_to_time = pd.Series(d["time"].to_numpy(), index=d["time_idx"].to_numpy())
    year_start = lambda y: int(d.loc[d["year"] == y, "time_idx"].min())
    year_end = lambda y: int(d.loc[d["year"] == y, "time_idx"].max())

    quantiles = C.TFT_QUANTILES if C.TFT_LOSS == "quantile" else None
    loss = QuantileLoss(quantiles=quantiles) if quantiles else MAE()

    pl.seed_everything(seed, workers=True)
    set_seed(seed)
    train_df = _segments(d, train_years)
    training = TimeSeriesDataSet(
        train_df, time_idx="time_idx", target=C.TARGET, group_ids=["series"],
        weight="w", max_encoder_length=enc, max_prediction_length=H,
        target_normalizer=target_normalizer,
        time_varying_known_reals=known, time_varying_unknown_reals=unknown,
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
        categorical_encoders={"series": NaNLabelEncoder(add_nan=True)},
    )

    def scope(lo, hi, min_pred):
        sub = d[(d["time_idx"] >= lo) & (d["time_idx"] <= hi)].copy()
        sub["series"] = "s0"
        return TimeSeriesDataSet.from_dataset(training, sub, min_prediction_idx=int(min_pred),
                                              stop_randomization=True, predict=False)

    gen = torch.Generator().manual_seed(seed)
    # batch assembly is slow for the long hourly windows: load in worker processes
    # (batch order still comes from the seeded sampler in the main process)
    nw = 6 if resolution == "hourly" else 0
    train_dl = training.to_dataloader(train=True, batch_size=cfg["bs"], num_workers=nw,
                                      persistent_workers=nw > 0,
                                      generator=gen)
    t_start, t_end = year_start(test_year), year_end(test_year)
    val_dl = None
    if val_year is not None:
        v_start, v_end = year_start(val_year), year_end(val_year)
        # early-stopping loss on windows whose decoder lies in the validation year
        val_loss_ds = scope(v_start - enc, min(v_end, t_start - 1), v_start)
        val_dl = val_loss_ds.to_dataloader(train=False, batch_size=cfg["bs"] * 4,
                                           num_workers=nw, persistent_workers=nw > 0)

    class WeightEMA(pl.Callback):
        """Exponential moving average of the weights over about `steps` training
        steps (the decay ramps up over the first steps). Validation, checkpoints
        and the final model use the averaged weights; training updates the raw
        ones. Smooths the epoch-to-epoch jumps of the validation loss."""

        def __init__(self, steps):
            self.decay = 1.0 - 1.0 / max(steps, 1)
            self.ema, self.raw, self.n = None, None, 0

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if self.raw is not None:                 # back to the raw weights
                pl_module.load_state_dict(self.raw)
                self.raw = None

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            sd = pl_module.state_dict()
            if self.ema is None:
                self.ema = {k: v.detach().clone() for k, v in sd.items()}
                return
            self.n += 1
            dec = min(self.decay, (1 + self.n) / (10 + self.n))
            with torch.no_grad():
                for k, v in sd.items():
                    if v.dtype.is_floating_point:
                        self.ema[k].mul_(dec).add_(v.detach(), alpha=1 - dec)
                    else:
                        self.ema[k].copy_(v)

        def _use_ema(self, pl_module):
            if self.ema is not None and self.raw is None:
                self.raw = {k: v.detach().clone() for k, v in pl_module.state_dict().items()}
                pl_module.load_state_dict(self.ema)

        def on_validation_start(self, trainer, pl_module):
            if not trainer.sanity_checking:
                self._use_ema(pl_module)

        def on_fit_end(self, trainer, pl_module):
            self._use_ema(pl_module)

    class StepTimer(pl.Callback):
        """Log the training speed every `every` optimizer steps (hourly runs)."""

        def __init__(self, every=25):
            self.every, self.t = every, None

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            n = trainer.global_step
            if n % self.every == 0:
                now = time.time()
                if self.t is not None:
                    log(f"  tft {resolution} H {H} seed {seed} bs {cfg['bs']} step {n} of "
                        f"{len(train_dl)} per epoch: {self.every / (now - self.t):.2f} steps/s")
                self.t = now

    ema_epochs = C.TFT_EMA_EPOCHS
    extra_cbs = [WeightEMA(int(round(ema_epochs * len(train_dl))))] if ema_epochs else []
    if resolution == "hourly":
        extra_cbs.append(StepTimer())
    # validation runs per training epoch (early-stopping patience counts these)
    vchecks = int(C.TFT_VAL_CHECKS.get(resolution, 1))

    model = TemporalFusionTransformer.from_dataset(
        training, learning_rate=lr, hidden_size=cfg["hidden_size"],
        attention_head_size=cfg["attention_head_size"], dropout=cfg["dropout"],
        lstm_layers=cfg["lstm_layers"], hidden_continuous_size=cfg["hidden_continuous_size"],
        loss=loss, optimizer="adamw", weight_decay=cfg["weight_decay"],
        reduce_on_plateau_patience=1000,   # default; never triggers before early stopping
    )
    ckdir = C.MODEL_DIR / resolution / fold / "tft"
    ckdir.mkdir(parents=True, exist_ok=True)
    name = f"tft__{variant}__H{H}__seed{seed}"
    ckpath = ckdir / f"{name}.ckpt"
    accel = "gpu" if (C.ACCELERATOR == "gpu" and torch.cuda.is_available()) else "cpu"
    device = torch.device("cuda" if accel == "gpu" else "cpu")
    t0 = time.time()
    if importance_only and (val_dl is None or not ckpath.exists()):
        raise FileNotFoundError(f"importance_only needs a fold with a validation year "
                                f"and the checkpoint {ckpath}")
    if val_dl is not None and importance_only:
        best = TemporalFusionTransformer.load_from_checkpoint(ckpath, map_location=device)
        best_epoch = epoch_from_checkpoint(ckpath)
    elif val_dl is not None and reuse_checkpoint and ckpath.exists():
        # a finished training run of this fold and seed (e.g. one whose
        # prediction step failed): reuse its best checkpoint
        best = TemporalFusionTransformer.load_from_checkpoint(ckpath)
        best_epoch = epoch_from_checkpoint(ckpath)
        epoch_file("tft", resolution, variant, H, seed, fold).write_text(json.dumps(
            {"best_epoch": best_epoch, "fold": fold, "encoder": enc, "lr": lr,
             "from_checkpoint": str(ckpath)}))
    elif val_dl is not None:
        class ValHistory(pl.Callback):
            def __init__(self):
                self.losses, self.train = [], []

            def on_validation_epoch_end(self, trainer, pl_module):
                v = trainer.callback_metrics.get("val_loss")
                if not trainer.sanity_checking and v is not None:
                    self.losses.append(float(v))
                    if resolution == "hourly" or vchecks > 1:
                        log(f"  tft {resolution} H {H} seed {seed} validation "
                            f"{len(self.losses)} (epoch {len(self.losses) / vchecks:g}): "
                            f"val_loss {float(v):.4f} ({time.time() - t0:.0f}s)")

            def on_train_epoch_end(self, trainer, pl_module):
                m = trainer.callback_metrics
                v = m.get("train_loss_epoch", m.get("train_loss"))
                if v is not None:
                    self.train.append(float(v))

        hist = ValHistory()
        ck = ModelCheckpoint(dirpath=ckdir, filename=name, monitor="val_loss", mode="min",
                             save_top_k=1, enable_version_counter=False)
        es = EarlyStopping(monitor="val_loss", patience=cfg["patience"], mode="min",
                           min_delta=cfg["min_delta"])
        trainer = pl.Trainer(max_epochs=cfg["max_epochs"], accelerator=accel, devices=1,
                             gradient_clip_val=cfg["grad_clip"],
                             callbacks=extra_cbs + [es, ck, hist],
                             val_check_interval=1.0 / vchecks,
                             enable_model_summary=False, enable_progress_bar=False,
                             logger=False, deterministic=C.TFT_DETERMINISTIC)
        trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)
        best = TemporalFusionTransformer.load_from_checkpoint(ck.best_model_path)
        best_check = int(np.argmin(hist.losses)) + 1
        best_epoch = best_check if vchecks == 1 else best_check / vchecks
        epoch_file("tft", resolution, variant, H, seed, fold).write_text(json.dumps(
            {"best_epoch": best_epoch, "best_check": best_check,
             "val_checks_per_epoch": vchecks, "fold": fold, "encoder": enc, "lr": lr,
             "bs": cfg["bs"], "normalizer": norm, "ema_epochs": ema_epochs,
             "best_val_loss": float(ck.best_model_score),
             "val_losses": hist.losses, "train_losses": hist.train}))
    else:
        f = epoch_file("tft", resolution, variant, H, seed, settings_fold(fold))
        info = json.loads(f.read_text()) if f.exists() else {}
        if info:
            best_epoch = info["best_epoch"]
        else:
            best_epoch = epoch_from_checkpoint(
                C.MODEL_DIR / resolution / "main" / "tft" / f"{name}.ckpt")
        vc = int(info.get("val_checks_per_epoch", 1))
        # train as long as the main-fold run did up to its best validation
        stop = dict(max_epochs=int(best_epoch)) if vc == 1 else \
            dict(max_epochs=None, max_steps=int(round(info["best_check"] * len(train_dl) / vc)))
        trainer = pl.Trainer(**stop, accelerator=accel, devices=1,
                             gradient_clip_val=cfg["grad_clip"], callbacks=extra_cbs,
                             enable_checkpointing=False,
                             enable_model_summary=False, enable_progress_bar=False,
                             logger=False, deterministic=C.TFT_DETERMINISTIC,
                             limit_val_batches=0)
        trainer.fit(model, train_dataloaders=train_dl)
        best = model
    log(f"tft {resolution} {fold} H {H} {variant} seed {seed}: {best_epoch} epochs, "
        f"encoder={enc}, lr={lr:g} ({time.time() - t0:.0f}s)")
    best = best.to(device).eval()

    def run_batches(ds, importance=False):
        """Forward pass batch by batch; keeps only predictions (and summed
        variable weights), so long hourly windows fit in GPU memory."""
        dl = ds.to_dataloader(train=False, batch_size=cfg["bs"] * 4, num_workers=nw)
        preds, dti, sums, n = [], [], None, 0
        with torch.no_grad():
            for x, _ in dl:
                x = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in x.items()}
                out = best(x)
                preds.append(out["prediction"].float().cpu().numpy())
                dti.append(x["decoder_time_idx"].cpu().numpy())
                if importance:
                    inter = best.interpret_output(out, reduction="sum")
                    part = {k: inter[f"{k}_variables"].float().cpu().numpy()
                            for k in ["encoder", "decoder", "static"]}
                    sums = part if sums is None else {k: sums[k] + part[k] for k in sums}
                    n += out["prediction"].shape[0]
        return np.concatenate(preds), np.concatenate(dti), sums, n

    def importance(splits):
        """Mean variable-selection weights over the windows whose whole decoder
        lies in each split's year; each block renormalized to sum to 1."""
        rows = []
        for split, a, b in splits:
            _, _, sums, n = run_batches(scope(a - enc, b, a), importance=True)
            for kind, names in [("encoder", best.encoder_variables),
                                ("decoder", best.decoder_variables),
                                ("static", best.static_variables)]:
                v = sums[kind] / n
                v = v / v.sum() if v.sum() > 0 else v
                rows += [{"block": kind, "variable": nm, "importance": float(x),
                          "split": split, "n_windows": n} for nm, x in zip(names, v)]
        return pd.DataFrame(rows)

    imp_splits = [("test", t_start, t_end)]
    if val_year is not None:
        imp_splits.append(("val", v_start, min(v_end, t_start - 1)))
    if importance_only:
        return None, importance(imp_splits)

    # predictions covering every target of the validation / test year at every lead
    outs = []
    plan = [("test", t_start, t_end, test_year)]
    if val_year is not None:
        plan.insert(0, ("val", v_start, min(v_end, t_start - 1), val_year))
    for split, a, b, yr in plan:
        hi = b + H - 1 if split == "test" else b
        ds = scope(a - H + 1 - enc, min(hi, len(d) - 1), a - H + 1)
        pred, dti, _, _ = run_batches(ds)
        o = _decode(pred, dti, idx_to_time, quantiles)
        o = o[(o["target_idx"] >= a) & (o["target_idx"] <= b)]
        o = o.drop_duplicates(["lead", "target_idx"])
        o["split"] = split
        outs.append(o)
    o = pd.concat(outs, ignore_index=True)
    o["y"] = df[C.TARGET].reindex(pd.DatetimeIndex(o["target_time"])).to_numpy()
    leads = store_leads or list(range(1, H + 1))
    o = o[o["lead"].isin(leads)]
    q = o[P.QUANTILE_COLS].to_numpy() if quantiles else None
    fr = P.frame(o, o["y_pred"].to_numpy(), resolution, fold, "tft", variant, seed,
                 o["lead"].to_numpy(), quantiles=q)

    # variable importance over windows whose whole decoder lies in the test
    # (and validation) year
    imp = None
    try:
        imp = importance(imp_splits)
    except Exception as e:                     # importance is optional
        log(f"tft importance failed: {e}")
    return fr, imp
