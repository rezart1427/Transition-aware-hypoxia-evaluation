"""
TST and TFT runs on the common samples, several seeds.

Examples
  python run_neural.py --model tst --resolution daily --folds main --leads headline
  python run_neural.py --model tst --resolution daily --folds main --leads all
  python run_neural.py --model tft --resolution daily --folds main fwd2025
  python run_neural.py --model tft --resolution hourly --folds main --seeds 0 1 2

TST is a direct model per lead. TFT is one model per prediction length H
(config.TFT[...]["encoder"] keys). Its lead-H output is saved as model "tft";
for the longest H every stored lead is also saved as model "tft-seq"
(lead-time curves from one model).
Folds without a validation year need their settings fold (main or tune2022)
first: they reuse its early-stopping epochs.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from src import data as D
from src import neural as N
from src import predtable as P


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def expand_folds(folds):
    out = []
    for f in folds:
        if f == "cv":
            out += [f"cv{y}" for y in C.CV_TEST_YEARS]
        else:
            out.append(f)
    # folds whose early-stopping epochs others reuse (main, tune2022) first
    return sorted(out, key=lambda f: (f != "main", f != "tune2022"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tst", "tft"], required=True)
    ap.add_argument("--resolution", choices=["daily", "hourly"], required=True)
    ap.add_argument("--folds", nargs="+", default=["main"])
    ap.add_argument("--leads", default="headline",
                    help="headline | all | 7,14,28 (TFT: prediction lengths H)")
    ap.add_argument("--variants", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--reuse-checkpoints", action="store_true",
                    help="TFT: reuse a finished checkpoint of the same fold and seed")
    a = ap.parse_args()

    df = D.load(a.resolution)
    res = a.resolution
    if a.model == "tft":
        hs = sorted(C.TFT[res]["encoder"])
        leads = hs if a.leads in ("headline", "all") else [int(x) for x in a.leads.split(",")]
    else:
        leads = {"headline": C.HEADLINE_LEADS[res], "all": C.LEADS[res]}.get(a.leads) or \
            [int(x) for x in a.leads.split(",")]

    for fold in expand_folds(a.folds):
        for lead in leads:
            for variant in a.variants:
                for seed in a.seeds:
                    tag = f"lead{lead}" if a.model == "tst" else f"H{lead}"
                    out = C.PRED_DIR / res / fold / f"{a.model}__{variant}__seed{seed}__{tag}.csv.gz"
                    if a.skip_existing and out.exists():
                        continue
                    t0 = time.time()
                    if a.model == "tst":
                        fr = N.run_tst(df, res, fold, lead, variant, seed, log=log)
                        P.write(fr, res, fold, "tst", variant, seed, tag=tag)
                    else:
                        H = lead
                        store = [L for L in C.LEADS[res] if L <= H]
                        if H not in store:
                            store.append(H)
                        fr, imp = N.run_tft(df, res, fold, H, variant, seed, log=log,
                                            store_leads=store,
                                            reuse_checkpoint=a.reuse_checkpoints)
                        P.write(fr[fr["lead"] == H], res, fold, "tft", variant, seed, tag=tag)
                        if H == max(C.TFT[res]["encoder"]):
                            seq = fr.assign(model="tft-seq")
                            P.write(seq, res, fold, "tft-seq", variant, seed, tag=tag)
                        if imp is not None and fold == "main":
                            d = C.RESULTS_DIR / "importance"
                            d.mkdir(parents=True, exist_ok=True)
                            # test year as before; validation year in __val
                            stem = f"{res}__tft__{variant}__H{H}__seed{seed}"
                            for split, sfx in [("test", ""), ("val", "__val")]:
                                part = imp[imp["split"] == split].drop(columns="split")
                                if len(part):
                                    part.to_csv(d / f"{stem}{sfx}.csv", index=False)
                    log(f"{a.model} {res} {fold} {tag} {variant} seed {seed} written "
                        f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
