"""Wrong state forecasts (3 mg/L) of each model against the null forecast
(the model's own errors circularly shifted in time inside each calendar quarter,
src/scoring.season_shift, as in src/scoring.state_space),
with the null 2.5-97.5% range. Headline leads, both test years."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
import config as C
import analyses as RC
from src import scoring as SC
rows = []
for res, leads in [("daily", [7, 14, 28]), ("hourly", [168])]:
    for fold in ["main", "fwd2025"]:
        _, wide, _, keys = RC.tables(res, fold)
        for L in leads:
            w = wide[wide["lead"] == L].sort_values("target_time")
            y = w["y_obs"].to_numpy()
            n = len(y)
            for key in keys:
                p = w[key].to_numpy()
                ok = (p < 3.0) == (y < 3.0)
                r_ = p - y
                rng = np.random.default_rng(0)
                ne = []
                for _ in range(C.STATE_SPACE_NULL_REPS):
                    ne.append(int((((y + SC.season_shift(w["target_time"], r_, L, rng)) < 3.0)
                                   != (y < 3.0)).sum()))
                lo, hi = np.percentile(ne, [2.5, 97.5])
                rows.append({"resolution": res, "year": 2024 if fold == "main" else 2025, "lead": L,
                             "key": key, "n": n, "wrong_model": int((~ok).sum()),
                             "wrong_null_mean": np.mean(ne), "wrong_null_lo": lo, "wrong_null_hi": hi})
t = pd.DataFrame(rows)
t["vs_null"] = np.where(t.wrong_model > t.wrong_null_hi, "more", np.where(t.wrong_model < t.wrong_null_lo, "fewer", "inside"))
t.to_csv("results/analyses/state_errors_vs_null.csv", index=False)
print(t.round(1).to_string())
