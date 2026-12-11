"""Write the agreed Sub-problem A handoff files (CLAUDE.md section 5) from the final outputs.
  results/scores/a_scores.parquet     review_id, a_score (isotonic-calibrated 0-1), a_flag (0/1 at the 1%-FPR threshold)
  results/scores/b_scores_lama.parquet review_id, ai_score  (= a_score; plugs into B's scripts as a third detector)
  results/a/a_detector_comparison.csv  long format: detector, test, slice, metric, value
  results/a/a_monthly_prevalence.csv   month, estimator, detector, share, ci_low, ci_high
Main sample only (54,448 reviews of 30+ words); booster and panel were not rebuilt locally, so they are not scored yet.
"""
import json, os, pandas as pd
R = "results/a"; os.makedirs("results/scores", exist_ok=True)
s = pd.read_parquet(f"{R}/a15_scores_shared.parquet")
a = pd.DataFrame({"review_id": s.review_id, "a_score": s.p_A_cal.astype(float), "a_flag": s.flag_A.astype(int)})
a.to_parquet("results/scores/a_scores.parquet", index=False)
a.rename(columns={"a_score": "ai_score"})[["review_id", "ai_score"]].to_parquet("results/scores/b_scores_lama.parquet", index=False)

rows = []
def add(det, test, sl, metric, val): rows.append(dict(detector=det, test=test, slice=sl, metric=metric, value=val))
fam = pd.read_csv(f"{R}/a14_by_family.csv")
name = {"A (ours), family held out": "ours", "fakespot": "fakespot", "hc3": "hc3", "stylometric_lr": "stylometric_lr"}
for _, r in fam.iterrows():
    for m in ["auroc", "tpr_at_1pct_fpr_test", "recall_scratch_at_threshold", "recall_rewrite_at_threshold", "recall_notes_at_threshold"]:
        add(name[r.detector], "synthetic_unseen_family" if r.detector.startswith("A") else "synthetic", r.family, m, r[m])
if os.path.exists(f"{R}/a23_extra_by_family.csv"):
    for _, r in pd.read_csv(f"{R}/a23_extra_by_family.csv").iterrows():
        for m in ["auroc", "tpr_at_1pct", "tpr_at_default", "rec_scratch_at_1pct", "rec_rewrite_at_1pct", "rec_notes_at_1pct"]:
            if m in r and pd.notna(r[m]): add(r.detector, "synthetic", r.family, m, r[m])
summ = json.load(open(f"{R}/a16_summary.json"))
dmap = {"A": "ours", "fakespot@0.5": "fakespot@0.5", "hc3@0.5": "hc3@0.5", "fakespot@1%FPR": "fakespot@1%FPR", "hc3@1%FPR": "hc3@1%FPR"}
for k, v in dmap.items():
    S = summ[k]
    for m in ["placebo_fpr", "tpr_unseen", "post_flag_rate", "corrected_post_share", "corr_rating_pre", "corr_loglen_pre"]:
        add(v, "placebo_prevalence", "main sample 30+ words", m, S[m])
    add(v, "placebo_prevalence", "main sample 30+ words", "corrected_post_ci_low", S["corrected_post_ci"][0])
    add(v, "placebo_prevalence", "main sample 30+ words", "corrected_post_ci_high", S["corrected_post_ci"][1])
for _, r in pd.read_csv(f"{R}/a16_robustness_fpr.csv").iterrows():
    add(dmap[r.detector], "robustness_fpr_pre", f"{r.variable}={r.level}", "fpr", r.fpr)
if os.path.exists(f"{R}/a23_extra_summary.json"):
    ex = json.load(open(f"{R}/a23_extra_summary.json"))
    for det, S in ex.items():
        if det == "ours_same_subsample": continue
        for m, v in S.items():
            if isinstance(v, (int, float)) and v is not None: add(det, "placebo_prevalence", "5,000-review subsample", m, v)
    for _, r in pd.read_csv(f"{R}/a23_extra_robustness.csv").iterrows():
        add(r.detector, "robustness_fpr_pre", f"{r.variable}={r.level} (subsample)", "fpr_at_1pct", r.fpr_at_1pct)
for det in ["ours", "fakespot", "hc3", "stylometric_lr", "fast_detectgpt", "desklib", "binoculars"]:
    add(det, "hand_labels", "200 blind labels", "accuracy", None)   # pending: labelling not finished
pd.DataFrame(rows).to_csv(f"{R}/a_detector_comparison.csv", index=False)

m = pd.read_csv(f"{R}/a16_monthly_corrected.csv"); x = pd.read_csv(f"{R}/a16_monthly_mixture.csv")
p = pd.concat([m.assign(estimator="rogan_gladen", detector=m.detector.map(dmap)).rename(columns={"corrected": "share", "ci_lo": "ci_low", "ci_hi": "ci_high"}),
               x.assign(estimator="mixture", detector="none").rename(columns={"alpha": "share", "ci_lo": "ci_low", "ci_hi": "ci_high"})])
p[["month", "estimator", "detector", "share", "ci_low", "ci_high"]].to_csv(f"{R}/a_monthly_prevalence.csv", index=False)
print("handoff written:", len(a), "reviews,", int(a.a_flag.sum()), "flagged;", len(rows), "comparison rows")
