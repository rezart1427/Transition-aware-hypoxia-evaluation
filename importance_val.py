"""
Predictor importance of TST and TFT on the validation year 2023 (main fold).
The trees get theirs from run_classic.py (results/importance/*__val.csv).

  TST: grouped block permutation, the same test as for the trees
       (neural.tst_permutation_importance; 20 repeats, block = max(lead, 7 d / 24 h)),
       from the saved weights of each seed.
  TFT: variable-selection weights averaged over the windows whose decoder lies
       in 2023 (neural.run_tft(importance_only=True)), from the saved checkpoints.
Nothing is trained and no predictions are rewritten. As a check, the RMSE of
each reloaded TST on 2023 is compared with its stored predictions, and the
TFT test-year weights with the stored test-year files.

  python importance_val.py --resolution daily
  python importance_val.py --resolution hourly
Output: results/importance/<res>__tst__all__lead<L>__seed<s>__val.csv,
        results/importance/<res>__tft__all__H<H>__seed<s>__val.csv,
        results/importance/<res>__importance_val_checks.csv

TST on the test year 2024, for comparison with 2023 as for the other models
(the trees and the TFT write their test-year files during their runs):
  python importance_val.py --resolution daily --models tst --split test
Output: results/importance/<res>__tst__all__lead<L>__seed<s>.csv,
        results/importance/<res>__importance_test_checks.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from src import data as D
from src import neural as N
from src import trees as T

LEADS = {"daily": [7, 14, 28], "hourly": [168]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", choices=["daily", "hourly"], required=True)
    ap.add_argument("--models", nargs="+", default=["tst", "tft"])
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="test: TST only (the TFT test-year weights come from run_neural.py)")
    a = ap.parse_args()
    if a.split == "test":
        a.models = [m for m in a.models if m == "tst"]
    sfx = "__val" if a.split == "val" else ""
    res = a.resolution
    df = D.load(res)
    out = C.RESULTS_DIR / "importance"
    out.mkdir(parents=True, exist_ok=True)
    checks = []
    for lead in LEADS[res]:
        for seed in C.SEEDS:
            if "tst" in a.models:
                block = max(lead, C.MIN_BLOCK[res])
                imp = N.tst_permutation_importance(df, res, "main", lead, "all", seed,
                                                   T.PREDICTOR_GROUPS[res], split=a.split,
                                                   block=block)
                imp.to_csv(out / f"{res}__tst__all__lead{lead}__seed{seed}{sfx}.csv", index=False)
                p = pd.read_csv(C.PRED_DIR / res / "main" / f"tst__all__seed{seed}__lead{lead}.csv.gz")
                p = p[p["split"] == a.split]        # n_reloaded and n_stored show whether the samples match
                stored = float(np.sqrt(np.mean((p["y_pred"] - p["y_true"]) ** 2)))
                checks.append({"model": "tst", "lead": lead, "seed": seed,
                               "rmse_reloaded": imp["base_rmse"].iloc[0], "rmse_stored": stored,
                               "n_reloaded": int(imp["n"].iloc[0]), "n_stored": len(p)})
                print(f"tst {res} lead {lead} seed {seed}: reloaded RMSE "
                      f"{imp['base_rmse'].iloc[0]:.4f}, stored {stored:.4f}", flush=True)
            if "tft" in a.models:
                _, imp = N.run_tft(df, res, "main", lead, "all", seed, importance_only=True)
                imp[imp["split"] == "val"].drop(columns="split").to_csv(
                    out / f"{res}__tft__all__H{lead}__seed{seed}__val.csv", index=False)
                old = pd.read_csv(out / f"{res}__tft__all__H{lead}__seed{seed}.csv")
                new = imp[imp["split"] == "test"].merge(old, on=["block", "variable"],
                                                        suffixes=("", "_stored"))
                checks.append({"model": "tft", "lead": lead, "seed": seed,
                               "max_abs_diff_test_weights":
                                   float((new["importance"] - new["importance_stored"]).abs().max()),
                               "n_variables_matched": len(new), "n_variables_stored": len(old)})
                print(f"tft {res} H {lead} seed {seed}: test weights vs stored, max |diff| "
                      f"{checks[-1]['max_abs_diff_test_weights']:.2e}", flush=True)
    pd.DataFrame(checks).to_csv(out / f"{res}__importance_{a.split}_checks.csv", index=False)


if __name__ == "__main__":
    main()
