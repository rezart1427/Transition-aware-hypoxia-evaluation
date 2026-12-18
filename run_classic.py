"""
Reference forecasts and tree models for any fold, lead and predictor variant.

Examples
  python run_classic.py --resolution daily --folds main --leads all
  python run_classic.py --resolution daily --folds fwd2025 --leads headline --models ridge rf xgb
  python run_classic.py --resolution hourly --folds main --models xgb --variants all memory_season all+lags

Hyperparameters are tuned on the validation year of the main fold at
config.TUNE_LEADS and reused (nearest tuned lead) everywhere else, except
in folds listed in config.SETTINGS_FOLD (cv2023 uses settings tuned on 2022).
  python run_classic.py --resolution daily --folds tune2022 cv --leads headline
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from src import baselines as B
from src import data as D
from src import predtable as P
from src import samples as S
from src import trees as T

REFERENCE = ["persistence", "climatology"]
ALL_MODELS = REFERENCE + ["ridge", "rf", "xgb"]


def param_file(resolution, model, variant, lead, tune_fold="main"):
    d = C.RESULTS_DIR / "params"
    d.mkdir(parents=True, exist_ok=True)
    tf = "" if tune_fold == "main" else f"__{tune_fold}"
    return d / f"{resolution}__{model}__{variant.replace('+', '-')}__lead{lead}{tf}.json"


def settings_fold(fold):
    """Fold whose tuned settings this fold uses (a tuning fold uses its own)."""
    return fold if fold in C.TUNING_FOLDS else C.SETTINGS_FOLD.get(fold, "main")


def nearest_tuned(resolution, lead):
    tl = C.TUNE_LEADS[resolution]
    return min(tl, key=lambda x: (abs(x - lead), -x))


def expand_folds(folds):
    out = []
    for f in folds:
        if f == "cv":
            out += [f"cv{y}" for y in C.CV_TEST_YEARS]
        else:
            out.append(f)
    return out


def leads_for(resolution, spec):
    if spec == "all":
        return C.LEADS[resolution]
    if spec == "headline":
        return C.HEADLINE_LEADS[resolution]
    return [int(x) for x in spec.split(",")]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def get_clim_window(df, resolution, tune_fold="main"):
    tf = "" if tune_fold == "main" else f"__{tune_fold}"
    f = C.RESULTS_DIR / "params" / f"{resolution}__climatology_window{tf}.json"
    if f.exists():
        return json.loads(f.read_text())["window"]
    w, scores = B.choose_clim_window(df, tune_fold, resolution)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"window": w, "val_rmse": scores}, indent=1))
    log(f"climatology window {w} d on {tune_fold} (validation RMSE {scores})")
    return w


def run(resolution, fold, lead, models, variants, df):
    tf = settings_fold(fold)
    tuning = fold in C.TUNING_FOLDS and lead in C.TUNE_LEADS[resolution]
    clim_w = get_clim_window(df, resolution, tf)

    if any(m in models for m in REFERENCE):
        smp, preds, info = B.run_reference(df, resolution, fold, lead, clim_w)
        for name in REFERENCE:
            if name in models:
                P.write(P.frame(smp, preds[name], resolution, fold, name, "ref", 0, lead),
                        resolution, fold, name, "ref", 0, tag=f"lead{lead}")
        (C.RESULTS_DIR / "params").mkdir(parents=True, exist_ok=True)
        (C.RESULTS_DIR / "params" / f"{resolution}__reference__{fold}__lead{lead}.json") \
            .write_text(json.dumps(info))

    if "ridge" in models:
        pf = param_file(resolution, "ridge", "memory", nearest_tuned(resolution, lead), tf)
        alpha = None
        if not tuning:
            if not pf.exists():
                raise RuntimeError(f"tune ridge first on fold {tf}: missing {pf}")
            alpha = json.loads(pf.read_text())["alpha"]
        smp, pred, info = B.run_ridge(df, resolution, fold, lead, alpha=alpha)
        if tuning:
            param_file(resolution, "ridge", "memory", lead, tf).write_text(json.dumps(info, default=str))
        P.write(P.frame(smp, pred, resolution, fold, "ridge", "memory", 0, lead),
                resolution, fold, "ridge", "memory", 0, tag=f"lead{lead}")

    for kind in [m for m in ["rf", "xgb"] if m in models]:
        for variant in variants:
            smp, cols = T.prepare(df, resolution, variant, lead, fold)
            pf = param_file(resolution, kind, variant, nearest_tuned(resolution, lead), tf)
            if tuning:
                t0 = time.time()
                params, table = T.tune(kind, smp, cols, resolution)
                pf.write_text(json.dumps(params))
                table.to_csv(pf.with_suffix(".tuning.csv"), index=False)
                log(f"tuned {kind} {variant} lead {lead} on {fold}: {params} ({time.time() - t0:.0f}s)")
            if not pf.exists():
                raise RuntimeError(f"tune {kind} {variant} first on fold {tf}: missing {pf}")
            params = json.loads(pf.read_text())
            model, pred = T.fit_predict(kind, smp, cols, params, resolution)
            P.write(P.frame(smp, pred, resolution, fold, kind, variant, 0, lead),
                    resolution, fold, kind, variant, 0, tag=f"lead{lead}")
            if fold == "main" and lead in C.HEADLINE_LEADS[resolution]:
                base = variant.partition("+")[0]
                groups = T.PREDICTOR_GROUPS[resolution]
                block = max(lead, C.MIN_BLOCK[resolution])
                d = C.RESULTS_DIR / "importance"
                d.mkdir(parents=True, exist_ok=True)
                # test year and validation year
                for split, suffix in [("test", ""), ("val", "__val")]:
                    imp = T.grouped_permutation_importance(model, smp, cols, groups,
                                                           split=split, block=block)
                    imp.to_csv(d / f"{resolution}__{kind}__{variant.replace('+', '-')}"
                                   f"__lead{lead}{suffix}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", choices=["daily", "hourly"], required=True)
    ap.add_argument("--folds", nargs="+", default=["main"])
    ap.add_argument("--leads", default="headline", help="all | headline | 7,14,28")
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--variants", nargs="+", default=["all"])
    a = ap.parse_args()

    df = D.load(a.resolution)
    leads = leads_for(a.resolution, a.leads)
    folds = expand_folds(a.folds)
    # tuning folds (main, tune2022) at tuning leads first, so every other run
    # finds its parameters
    order = sorted(leads, key=lambda L: (L not in C.TUNE_LEADS[a.resolution], L))
    folds = sorted(folds, key=lambda f: f not in C.TUNING_FOLDS)
    for fold in folds:
        for lead in order:
            t0 = time.time()
            run(a.resolution, fold, lead, a.models, a.variants, df)
            log(f"{a.resolution} {fold} lead {lead} done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
