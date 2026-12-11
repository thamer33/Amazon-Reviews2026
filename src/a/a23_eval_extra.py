"""Evaluate all zero-shot / off-the-shelf detectors on the common 8,495-text set (a17 + a22), next to ours.
Detectors: desklib DeBERTa (p_desklib; default cut-off 0.5), Binoculars (bino_ai = -score; default cut-off: the
published 'low-FPR' threshold 0.8536 on the raw score, i.e. bino_ai >= -0.8536, calibrated for Falcon-7B so only
indicative here), Fast-DetectGPT (fdg; no default cut-off), plus ours (p_A) where the text is in the shared sample.
For each: threshold at 1% FPR on 1,000 calibration humans; per-family AUROC and TPR (all twins vs 1,300 test humans)
at that threshold and at the default; pre-ChatGPT placebo FPR and post-ChatGPT flag rate on the 5,000 subsample
(sample-weighted); Rogan-Gladen corrected post share; FPR by length band, rating and verified status.
Outputs: results/a23_extra_by_family.csv, results/a23_extra_robustness.csv, results/a23_extra_summary.json
"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
d = pd.read_parquet("results/a/a17_fastdetectgpt_scores.parquet")
x = pd.read_parquet("results/a/a22_extra_scores.parquet")
for c in ["p_desklib", "bino_ai"]:
    if c in x: d[c] = x[c].values
sh = pd.read_parquet("results/a/a15_scores_shared.parquet")[["review_id", "n_words", "verified_purchase", "flag_A", "p_A"]]
sh["review_id"] = sh.review_id.astype(str)
d = d.merge(sh, on="review_id", how="left")
FAM = {"qwen7b": "Qwen", "llama8b": "Llama", "gpt": "GPT", "claude": "Claude"}
DET = {"desklib": ("p_desklib", 0.5), "binoculars": ("bino_ai", -0.8536), "fast_detectgpt": ("fdg", None)}
DET = {k: v for k, v in DET.items() if v[0] in d}
cal, th, ai, ss = (d[d.set == s] for s in ["calib_human", "test_human", "ai_twin", "shared_sample"])
pre, post = ss[~ss.post_chatgpt.astype(bool)], ss[ss.post_chatgpt.astype(bool)]
def wrate(g, f): return float((g.sample_weight * f).sum() / g.sample_weight.sum())
rows, rob, summ = [], [], {}
for name, (col, default) in DET.items():
    thr = float(np.quantile(cal[col], .99)); h = th[col].values
    S = dict(threshold_1pct=thr, default_cutoff=default, test_human_fpr_at_thr=float((h >= thr).mean()),
             test_human_fpr_at_default=None if default is None else float((h >= default).mean()))
    tprs = []
    for g, a in ai.groupby("generator"):
        y = np.r_[np.zeros(len(h)), np.ones(len(a))]
        r = dict(detector=name, family=FAM[g], n_ai=len(a), auroc=roc_auc_score(y, np.r_[h, a[col].values]),
                 tpr_at_1pct=float((a[col] >= thr).mean()),
                 tpr_at_default=None if default is None else float((a[col] >= default).mean()),
                 **{f"rec_{m}_at_1pct": float((v[col] >= thr).mean()) for m, v in a.groupby("mode")})
        rows.append(r); tprs.append(r["tpr_at_1pct"])
    S["tpr_mean_families_at_1pct"] = float(np.mean(tprs))
    for cut, lab in [(thr, "1pct"), (default, "default")]:
        if cut is None: continue
        fpr, p = wrate(pre, pre[col] >= cut), wrate(post, post[col] >= cut)
        tpr = float(np.mean([(a[col] >= cut).mean() for _, a in ai.groupby("generator")]))
        S[f"placebo_fpr_{lab}"], S[f"post_flag_{lab}"], S[f"tpr_mean_{lab}"] = fpr, p, tpr
        S[f"corrected_post_share_{lab}"] = float(np.clip((p - fpr) / max(tpr - fpr, 1e-6), 0, 1))
    S["corr_rating_pre"] = float(np.corrcoef(pre[col], pre.rating)[0, 1])
    S["corr_loglen_pre"] = float(np.corrcoef(pre[col], np.log(pre.n_words))[0, 1])
    pr = pre.assign(len_band=pd.cut(pre.n_words, [29, 60, 150, 10_000], labels=["30-60", "61-150", "150+"]))
    for var in ["len_band", "rating", "verified_purchase"]:
        for lev, g in pr.groupby(var, observed=True):
            rob.append(dict(detector=name, variable=var, level=str(lev), n=len(g), fpr_at_1pct=wrate(g, g[col] >= thr),
                            fpr_at_default=None if default is None else wrate(g, g[col] >= default)))
    summ[name] = S
# ours on the same 2,500 + 2,500 subsample, for a like-for-like comparison
summ["ours_same_subsample"] = dict(placebo_fpr=wrate(pre, pre.flag_A.astype(float)), post_flag=wrate(post, post.flag_A.astype(float)))
pd.DataFrame(rows).to_csv("results/a/a23_extra_by_family.csv", index=False)
pd.DataFrame(rob).to_csv("results/a/a23_extra_robustness.csv", index=False)
json.dump(summ, open("results/a/a23_extra_summary.json", "w"), indent=2, default=float)
print(pd.DataFrame(rows).round(3).to_string()); print(json.dumps(summ, indent=1, default=float))
