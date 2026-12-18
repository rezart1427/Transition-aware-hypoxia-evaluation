"""
Random hyperparameter search for TST and TFT.

Search space and budget: config.HP_SEARCH. Per model and lead:
  stage 1  n_configs random configurations (lookback up to 4x the lead, batch
           size, learning rate, model size, layers), each with stage1_seeds;
  summary  the choice is the configuration with the lowest mean validation
           RMSE over stage1_seeds (seeds 0, 1 and 42). The chosen settings then go
           into config and are run with all five seeds (run_neural.py).
  stage 2  (off: `top` = 0) reruns the best configurations with the other
           seeds of config.SEEDS.
Only the validation year (2023, main fold) is scored here; test predictions
are written but not read. Everything goes to hpsearch/<res>/<model>/H<lead>/.
Work is split over queues that can run side by side (--queue i --n-queues k).

--fold tune2022 runs the same configurations and seeds on fold tune2022
(train 2019-2021, validation 2022). Its choice (--summary --select-folds
tune2022) gives the settings of the cross-validation fold that tests 2023 and
is written to <model>_summary_tune2022.csv / <model>_choice_tune2022.csv.

  python run_hpsearch.py --model tft --resolution daily --stage 1 --queue 0 --n-queues 4
  python run_hpsearch.py --model tft --resolution daily --summary
  python run_hpsearch.py --model tst --resolution daily --list     # show the configurations
  python run_hpsearch.py --model tft --resolution daily --stage 1 --fold tune2022 --queue 0 --n-queues 4
  python run_hpsearch.py --model tft --resolution daily --summary --select-folds tune2022
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
C.USE_TUNED = False   # the search sets every setting itself
from src import data as D
from src import neural as N
from src import predtable as P

ORIG = {"tst": copy.deepcopy(C.TST), "tft": copy.deepcopy(C.TFT)}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def configurations(model, res, lead):
    """The random configurations of one model and lead (same on every call)."""
    hp, sp = C.HP_SEARCH, C.HP_SEARCH["space"][res]
    lbs = [x for x in sp["lookback"] if x <= hp["lookback_max_ratio"] * lead]
    rng = np.random.default_rng([hp["sample_seed"], 0 if model == "tst" else 1, lead])
    lo, hi = np.log10(sp["lr"][0]), np.log10(sp["lr"][1])
    out, seen = [], set()
    for _ in range(100000):
        if len(out) == hp["n_configs"]:
            break
        c = {"lookback": int(rng.choice(lbs)), "bs": int(rng.choice(sp["bs"])),
             "lr": float(f"{10 ** rng.uniform(lo, hi):.2g}"),   # log-uniform, 2 significant digits
             "size": int(rng.choice(sp["size"])),
             "layers": int(rng.choice(sp["layers"][model]))}
        k = tuple(sorted(c.items()))
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def apply(model, res, lead, c):
    """Set one configuration in config (fresh copy of the configured settings)."""
    if model == "tst":
        cfg = copy.deepcopy(ORIG["tst"][res])
        cfg.update(lookback={lead: c["lookback"]}, lr={lead: c["lr"]}, bs=c["bs"],
                   d_model=c["size"], d_ff=2 * c["size"], n_heads=max(2, c["size"] // 16),
                   n_layers=c["layers"])
        C.TST[res] = cfg
    else:
        cfg = copy.deepcopy(ORIG["tft"][res])
        cfg["encoder"][lead] = c["lookback"]
        cfg["lr"][lead] = c["lr"]
        cfg.update(bs=c["bs"], hidden_size=c["size"],
                   hidden_continuous_size=max(8, c["size"] // 2), lstm_layers=c["layers"])
        C.TFT[res] = cfg


def lead_dir(model, res, lead):
    return C.HP_SEARCH_DIR / res / model / f"H{lead}"


def records(model, res, lead):
    """All run records of one model and lead; column `fold` (older main-fold
    records have none and are set to main)."""
    recs = []
    for f in sorted(lead_dir(model, res, lead).glob("runs_*.jsonl")):
        recs += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    r = pd.DataFrame(recs)
    if len(r):
        r["fold"] = r["fold"].fillna("main") if "fold" in r else "main"
    return r


def run_one(df, filled, model, res, lead, cid, c, seed, queue, fold="main"):
    root = lead_dir(model, res, lead) / f"c{cid:03d}"
    tag = f"lead{lead}" if model == "tst" else f"H{lead}"
    pred = root / "preds" / res / fold / f"{model}__all__seed{seed}__{tag}.csv.gz"
    if pred.exists():
        return
    C.PRED_DIR, C.MODEL_DIR, C.RESULTS_DIR = root / "preds", root / "models", root / "results"
    apply(model, res, lead, c)
    rec = {"model": model, "resolution": res, "fold": fold, "lead": lead, "cid": cid,
           "seed": seed, **c}
    t0 = time.time()
    try:
        if model == "tst":
            fr = N.run_tst(df, res, fold, lead, "all", seed, log=log)
        else:
            fr, _ = N.run_tft(df, res, fold, lead, "all", seed, log=log, store_leads=[lead])
        v = fr[(fr["split"] == "val") & (fr["lead"] == lead)]
        tt = pd.DatetimeIndex(pd.to_datetime(v["target_time"], utc=True))
        obs = ~filled.reindex(tt).fillna(True).to_numpy(bool)
        err = (v["y_pred"] - v["y_true"]).to_numpy()[obs]
        ep = json.loads(N.epoch_file(model, res, "all", lead, seed, fold).read_text())
        P.write(fr, res, fold, model, "all", seed, tag=tag)
        rec.update({"val_rmse": float(np.sqrt(np.mean(err ** 2))), "n_val": int(obs.sum()),
                    "best_epoch": ep["best_epoch"]})
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
    rec["seconds"] = round(time.time() - t0)
    name = f"runs_q{queue}.jsonl" if fold == "main" else f"runs_{fold}_q{queue}.jsonl"
    with open(lead_dir(model, res, lead) / name, "a") as f:
        f.write(json.dumps(rec) + "\n")
    log(f"{model} {res} {fold} H{lead} c{cid:03d} seed {seed}: val RMSE {rec.get('val_rmse')} "
        f"{rec.get('error', '')} ({rec['seconds']}s)")


def top_configs(model, res, lead):
    r = records(model, res, lead)
    r = r[r["fold"] == "main"] if len(r) else r
    s1 = C.HP_SEARCH["stage1_seeds"]
    r = r[r["seed"].isin(s1) & r["val_rmse"].notna()] if len(r) and "val_rmse" in r else r
    if r.empty:
        return []
    g = r.groupby("cid")["val_rmse"].agg(["mean", "count"])
    g = g[g["count"] == len(s1)].sort_values("mean")
    return [int(x) for x in g.index[:C.HP_SEARCH["top"]]]


def fold_table(r, s1):
    """Per configuration: mean and sd of validation RMSE over the seeds s1."""
    ok = r[r["val_rmse"].notna()] if "val_rmse" in r else r.iloc[0:0]
    ok = ok[ok["seed"].isin(s1)]
    return ok.groupby("cid").agg(mean=("val_rmse", "mean"), sd=("val_rmse", "std"),
                                 seeds=("seed", "nunique"), epoch=("best_epoch", "median"),
                                 seconds=("seconds", "median")).reset_index()


def summary(model, res, leads, folds=("main",)):
    """Choice per lead: lowest mean validation RMSE over the stage-1 seeds
    (runs with other seeds are ignored). With several folds, the mean of the
    per-fold means, and only configurations complete in every fold."""
    s1 = C.HP_SEARCH["stage1_seeds"]
    folds = tuple(folds)
    single = folds == ("main",)
    rows = []
    for lead in leads:
        cfgs = configurations(model, res, lead)
        r = records(model, res, lead)
        if r.empty:
            continue
        per = {f: fold_table(r[r["fold"] == f], s1) for f in folds}
        if single:
            g = per["main"]
            g["complete"] = g["seeds"] == len(s1)
            cols = ["seeds", "mean", "sd", "epoch", "seconds"]
        else:
            g = None
            for f in folds:
                t = per[f][["cid", "mean", "sd", "seeds", "epoch"]].rename(
                    columns=lambda k, f=f: k if k == "cid" else f"{k}_{f}")
                g = t if g is None else g.merge(t, on="cid", how="outer")
            g["mean"] = g[[f"mean_{f}" for f in folds]].mean(axis=1, skipna=False)
            g["complete"] = np.logical_and.reduce([g[f"seeds_{f}"] == len(s1) for f in folds])
            cols = [f"mean_{f}" for f in folds] + ["mean"] + [f"epoch_{f}" for f in folds]
        for k in ["lookback", "bs", "lr", "size", "layers"]:
            g[k] = [cfgs[int(i)][k] for i in g["cid"]]
        g["lead"] = lead
        full = g[g["complete"]]
        g["chosen"] = g["cid"] == (full.loc[full["mean"].idxmin(), "cid"] if len(full) else -1)
        rows.append(g)
        n_err = int(r.loc[r["fold"].isin(folds), "error"].notna().sum()) if "error" in r else 0
        print(f"== {model} {res} lead {lead}, folds {'+'.join(folds)}, seeds {s1}: {n_err} failed "
              f"runs, {len(full)} of {len(cfgs)} configurations complete")
        show = g.sort_values(["complete", "mean"], ascending=[False, True]).head(10)
        print(show[["cid", "lookback", "bs", "lr", "size", "layers"] + cols + ["chosen"]]
              .round(4).to_string(index=False))
    if rows:
        out = pd.concat(rows, ignore_index=True)
        d = C.RESULTS_DIR / res / "hpsearch"
        d.mkdir(parents=True, exist_ok=True)
        sfx = "" if single else "_" + "+".join(folds)
        out.to_csv(d / f"{model}_summary{sfx}.csv", index=False)
        out[out["chosen"]].to_csv(d / f"{model}_choice{sfx}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tst", "tft"], required=True)
    ap.add_argument("--resolution", choices=["daily", "hourly"], required=True)
    ap.add_argument("--leads", default="headline", help="headline or e.g. 7,28")
    ap.add_argument("--stage", type=int, choices=[1, 2])
    ap.add_argument("--queue", type=int, default=0)
    ap.add_argument("--n-queues", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="run only this many tasks (testing)")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--fold", default="main", choices=["main", "tune2022"],
                    help="fold of the runs (tune2022: validation 2022)")
    ap.add_argument("--select-folds", default="main",
                    help="summary: fold whose validation RMSE selects the settings (main or tune2022)")
    a = ap.parse_args()
    res, model = a.resolution, a.model
    leads = C.HEADLINE_LEADS[res] if a.leads == "headline" else [int(x) for x in a.leads.split(",")]

    if a.list:
        for lead in leads:
            for i, c in enumerate(configurations(model, res, lead)):
                print(model, res, lead, f"c{i:03d}", c)
        return
    if a.summary:
        summary(model, res, leads, a.select_folds.split(","))
        return
    if a.fold != "main" and a.stage != 1:
        sys.exit("--fold tune2022 runs stage 1 only")

    tasks = []
    for lead in leads:
        cfgs = configurations(model, res, lead)
        lead_dir(model, res, lead).mkdir(parents=True, exist_ok=True)
        if a.stage == 1:
            ids, seeds = range(len(cfgs)), C.HP_SEARCH["stage1_seeds"]
        else:
            ids = top_configs(model, res, lead)
            seeds = [s for s in C.SEEDS if s not in C.HP_SEARCH["stage1_seeds"]]
        tasks += [(cid, lead, seed, cfgs[cid]) for cid in ids for seed in seeds]
    tasks.sort(key=lambda t: (t[0], t[1], t[2]))
    tasks = tasks[a.queue::a.n_queues]
    if a.limit:
        tasks = tasks[:a.limit]
    log(f"{model} {res} {a.fold} stage {a.stage} queue {a.queue}/{a.n_queues}: {len(tasks)} runs")
    df = D.load(res)
    filled = df["target_filled"].astype(bool)
    for cid, lead, seed, c in tasks:
        run_one(df, filled, model, res, lead, cid, c, seed, a.queue, a.fold)


if __name__ == "__main__":
    main()
