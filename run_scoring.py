"""
Score every saved prediction on common target dates.

  python run_scoring.py --resolution daily --fold main
  python run_scoring.py --resolution hourly --fold main
  python run_scoring.py --resolution daily --fold fwd2025
  python run_scoring.py --resolution daily --fold cv      # cv2020 ... cv2023

Writes CSV tables to results/<resolution>/<fold>/ and a short summary.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from src import data as D
from src import predtable as P
from src import samples as S
from src import scoring as SC

ORDER = ["persistence:ref", "climatology:ref", "ridge:memory",
         "rf:all", "xgb:all", "tst:all", "tft:all", "tft-seq:all"]


def is_seq(k):
    """Lead-curve output of a multi-horizon model (e.g. "tft-seq:all")."""
    return k.split(":")[0].endswith("-seq")


def ordered(keys):
    return sorted(keys, key=lambda k: (ORDER.index(k) if k in ORDER else len(ORDER), k))


def score_fold(df, p, resolution, fold, outdir, leads_spec):
    outdir.mkdir(parents=True, exist_ok=True)
    keys = ordered(p["key"].unique())
    # headline-lead tables: common dates of the direct forecasts only. The
    # "-seq" curve outputs (e.g. short leads of the 28 d TFT) can miss the end
    # of the record and are scored on the lead-curve tables only.
    wide_all = SC.common_set(p, keys, "test")
    keys = [k for k in keys if not is_seq(k)]
    wide = SC.common_set(p, keys, "test")
    leads = sorted(wide_all["lead"].unique())
    headline = [L for L in C.HEADLINE_LEADS[resolution] if L in leads]
    if leads_spec == "headline":
        leads = headline

    cont, pair, ev, tr, trr, epi, seeds = [], [], [], [], [], [], []
    seqd = []
    obs_eps = None
    for L in leads:
        if L in headline:
            k = SC.keys_at(wide, keys, L)
        else:
            k = SC.keys_at(wide_all, ordered(p["key"].unique()), L)
        w = wide if L in headline else wide_all
        for period in C.PERIODS:
            cont.append(SC.continuous_table(w, k, resolution, L, period))
        # steps of the multi-step model at the shorter headline leads: scored on
        # the dates that model covers, against the references
        if L in headline and L != max(headline):
            kseq = [x for x in SC.keys_at(wide_all, ordered(p["key"].unique()), L) if is_seq(x)]
            if kseq:
                kk = [x for x in SC.REFS if x in wide_all.columns] + kseq
                # the model trained for this lead, on the same dates (for a
                # like-with-like comparison with the step of the multi-step model)
                direct = [x.replace("-seq", "") for x in kseq
                          if x.replace("-seq", "") in SC.keys_at(wide_all, keys, L)]
                for period in C.PERIODS:
                    c = SC.continuous_table(wide_all, kk + direct, resolution, L, period)
                    cont.append(c[c["key"].isin(kseq)])
                    seqd.append(c[c["key"].isin(kseq + direct)])
        if L in headline:
            for period in ["Full", "JAS"]:
                pair.append(SC.pairwise_table(wide, k, resolution, L, period))
            for period in ["JAS", "Full"]:
                ev.append(SC.event_table(wide, k, L, period))
            tr.append(SC.transition_table(wide, k, L))
            trr.append(SC.transition_recall(wide, k, L))
            e, obs_eps = SC.episode_table(wide, k, L, resolution)
            epi.append(e)

    # per-seed scores of neural models on the same target dates
    multi = p[p["seed"] >= 0].groupby("key")["seed"].nunique()
    for key in multi[multi > 1].index:
        for L in headline:
            w = wide[wide["lead"] == L][["target_time", "y_obs"]]
            q = p[(p["key"] == key) & (p["lead"] == L) & (p["split"] == "test") & (p["seed"] >= 0)]
            for sd, g in q.groupby("seed"):
                m = w.merge(g[["target_time", "y_pred"]], on="target_time")
                for period, mon in [("Full", C.PERIODS["Full"]), ("JAS", C.PERIODS["JAS"])]:
                    mm = m[SC.months(m["target_time"]).isin(mon)]
                    seeds.append({"key": key, "lead": L, "seed": sd, "period": period,
                                  **SC.continuous(mm["y_obs"], mm["y_pred"])})

    def save(rows, name):
        if rows:
            t = pd.concat(rows, ignore_index=True) if isinstance(rows[0], pd.DataFrame) \
                else pd.DataFrame(rows)
            t.to_csv(outdir / f"{name}.csv", index=False)
            return t

    t_cont = save(cont, "continuous")
    save(seqd, "continuous_seq_dates")
    save(pair, "pairwise")
    t_ev = save(ev, "events")
    t_tr = save(tr, "transitions")
    save(trr, "transition_recall")
    t_epi = save(epi, "episodes")
    t_seed = save(seeds, "seeds")
    if obs_eps is not None:
        obs_eps.to_csv(outdir / "observed_episodes.csv", index=False)

    # state-space maps with null forecast, longest headline lead
    if headline:
        L = headline[-1]
        bins_do = np.arange(0, 13.5, 0.25 if resolution == "hourly" else 0.5)
        bins_d = np.arange(-4, 4.01, 0.25 if resolution == "hourly" else 0.5)
        mc = 5
        ov = []
        for key in SC.keys_at(wide, keys, L):
            if key == "persistence:ref":
                continue
            m, o = SC.state_space(wide, key, L, bins_do, bins_d, mc)
            m.to_csv(outdir / f"statespace__{key.replace(':', '-')}__lead{L}.csv", index=False)
            ov.append(o)
        pd.DataFrame(ov).to_csv(outdir / f"statespace_overall_lead{L}.csv", index=False)

    # probabilities of DO < threshold from validation residuals (JAS targets)
    _, val, _ = S.fold_years(fold)
    if val is not None:
        vwide = SC.common_set(p, keys, "val")
        prow, rel = [], []
        for L in headline:
            wt = wide[(wide["lead"] == L)]
            wt = wt[SC.months(wt["target_time"]).isin(C.PERIODS["JAS"])].sort_values("target_time")
            wv = vwide[vwide["lead"] == L]
            block = max(L, C.MIN_BLOCK[resolution])
            for thr in C.THRESHOLDS:
                obs = wt["y_obs"].to_numpy() < thr
                probs = {}
                for key in SC.keys_at(wide, keys, L):
                    if key not in wv.columns or wv[key].isna().all():
                        continue
                    res = (wv["y_obs"] - wv[key]).dropna().to_numpy()
                    probs[key] = SC.residual_probability(res, wt[key].to_numpy(), thr)
                # paired test of each Brier score against the climatology's:
                # moving-block bootstrap (same resamples for all models) and
                # Diebold-Mariano on the squared probability errors
                o = obs.astype(float)
                boot = {k: b ** 2 for k, b in SC.boot_rmse(o, probs, block).items()}
                ref = "climatology:ref"
                for key, prob in probs.items():
                    s, r = SC.probability_scores(obs, prob)
                    if ref in probs and key != ref:
                        d = boot[key] - boot[ref]
                        s["brier_minus_clim"] = s["brier"] - float(np.mean((probs[ref] - o) ** 2))
                        s["brier_minus_clim_lo"], s["brier_minus_clim_hi"] = np.percentile(d, [2.5, 97.5])
                        s["dm_clim_stat"], s["dm_clim_p"] = SC.dm_test(o, prob, probs[ref], L)
                    prow.append({"lead": L, "threshold": thr, "key": key, "n": len(obs),
                                 "events": int(obs.sum()), **s})
                    r.insert(0, "key", key); r.insert(0, "threshold", thr); r.insert(0, "lead", L)
                    rel.append(r)
        save(prow, "probability")
        save(rel, "reliability")

    write_summary(outdir, resolution, fold, t_cont, t_ev, t_tr, t_epi, t_seed, wide, headline)


def fmt(x, nd=2):
    return "" if pd.isna(x) else f"{x:.{nd}f}"


def write_summary(outdir, resolution, fold, cont, ev, tr, epi, seeds, wide, headline):
    L = [f"# {resolution} / {fold}", ""]
    for lead in headline:
        n = int((wide["lead"] == lead).sum())
        L.append(f"## Lead {lead} ({n} common test targets)")
        for period in ["Full", "JAS", "OND"]:
            c = cont[(cont["lead"] == lead) & (cont["period"] == period)]
            L.append(f"\n{period}: RMSE [95% CI] | skill vs persistence | vs climatology")
            for _, r in c.iterrows():
                L.append(f"- {r['key']:22s} {fmt(r['RMSE'])} [{fmt(r['RMSE_lo'])}, {fmt(r['RMSE_hi'])}]"
                         f" | {fmt(r.get('skill_persistence'))}"
                         f" | {fmt(r.get('skill_climatology'))} [{fmt(r.get('skill_climatology_lo'))}, {fmt(r.get('skill_climatology_hi'))}]")
        if tr is not None:
            t = tr[tr["lead"] == lead]
            L.append("\nTransitions (POD | precision | Peirce):")
            for _, r in t.iterrows():
                L.append(f"- {r['key']:22s} {r['problem']:30s} {fmt(r['POD_recall'])} | "
                         f"{fmt(r['precision'])} | {fmt(r['peirce'])}  (n={r['n_issue_state']})")
        if epi is not None:
            e = epi[epi["lead"] == lead]
            L.append("\nEpisodes (hits/misses/false, timing errors):")
            for _, r in e.iterrows():
                L.append(f"- {r['key']:22s} {r['event']:6s} {r['hits']}/{r['misses']}/{r['false']}"
                         f"  [{r['timing_errors']}]")
        L.append("")
    if seeds is not None:
        s = seeds.groupby(["key", "lead", "period"])["RMSE"].agg(["mean", "std", "min", "max"])
        L.append("## Seed spread (RMSE)\n" + s.round(3).to_string())
    (outdir / "summary.md").write_text("\n".join(L))


def score_cv(df, resolution, outdir, leads_spec, prefix="cv"):
    """Score the family of one-year-out folds cv2020 ... cv2023."""
    outdir.mkdir(parents=True, exist_ok=True)
    cont, epi, obs_all = [], [], []
    for y in C.CV_TEST_YEARS:
        fold = f"{prefix}{y}"
        try:
            p = SC.add_seed_ensembles(SC.attach_truth(P.load(resolution, fold=fold), df))
        except FileNotFoundError:
            continue
        keys = [k for k in ordered(p["key"].unique()) if not is_seq(k)]
        wide = SC.common_set(p, keys, "test")
        for L in C.HEADLINE_LEADS[resolution]:
            k = SC.keys_at(wide, keys, L)
            if not k:
                continue
            for period in ["Full", "JAS", "OND"]:
                c = SC.continuous_table(wide, k, resolution, L, period)
                c.insert(0, "test_year", y)
                cont.append(c)
            e, o = SC.episode_table(wide, k, L, resolution)
            e.insert(0, "test_year", y)
            epi.append(e)
            o.insert(0, "test_year", y)
            o.insert(1, "lead", L)
            obs_all.append(o)
    cont = pd.concat(cont, ignore_index=True)
    cont.to_csv(outdir / "continuous_by_year.csv", index=False)
    epi = pd.concat(epi, ignore_index=True)
    epi.to_csv(outdir / "episodes_by_year.csv", index=False)
    pd.concat(obs_all).to_csv(outdir / "observed_episodes_by_year.csv", index=False)

    cont["rank"] = cont.groupby(["test_year", "lead", "period"])["RMSE"].rank()
    rank = cont.pivot_table(index=["lead", "period", "key"], columns="test_year", values="rank")
    rank.to_csv(outdir / "rank_by_year.csv")
    pooled = epi.groupby(["lead", "key", "event"])[["n_observed", "hits", "misses", "false"]].sum()
    pooled.to_csv(outdir / "episodes_pooled.csv")
    skill = cont.pivot_table(index=["lead", "period", "key"], columns="test_year",
                             values="skill_climatology")
    skill.to_csv(outdir / "skill_vs_climatology_by_year.csv")
    (outdir / "summary.md").write_text(
        f"# {prefix}\n\n## RMSE rank by test year\n" + rank.round(1).to_string() +
        "\n\n## Skill vs climatology by test year\n" + skill.round(2).to_string() +
        "\n\n## Pooled episodes\n" + pooled.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", choices=["daily", "hourly"], required=True)
    ap.add_argument("--fold", default="main")
    ap.add_argument("--leads", default="all", help="all | headline")
    a = ap.parse_args()
    df = D.load(a.resolution)
    out = C.RESULTS_DIR / a.resolution / a.fold
    if a.fold == "cv":
        score_cv(df, a.resolution, out, a.leads, prefix=a.fold)
        return
    p = SC.add_seed_ensembles(SC.attach_truth(P.load(a.resolution, fold=a.fold), df))
    score_fold(df, p, a.resolution, a.fold, out, a.leads)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
