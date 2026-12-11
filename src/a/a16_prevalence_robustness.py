"""Prevalence (RQ-A2), drivers (RQ-A3) and robustness for the final detector, on the shared sample.

Detectors compared: A (final, calibrated threshold at 1% FPR on held-out humans), Fakespot and HC3 at
0.5 (Thamer's rule) and at their own 1% FPR thresholds (from a14).
1) Error-corrected monthly share (Rogan-Gladen): pi = (p - FPR) / (TPR - FPR), truncated to [0, 1].
   p = sample-weighted flagged share in the month; FPR = weighted flag rate on pre-ChatGPT reviews (placebo);
   TPR = sensitivity on AI families the detector never saw (A: mean leave-one-family-out TPR; off-the-shelf:
   mean TPR over all twin families). Bootstrap (B resamples) resamples reviews within month, the placebo
   reviews (FPR) and the AI test twins (TPR).
2) Corpus-level mixture (Liang et al., 2024): each month's reviews ~ (1-a) P_H + a P_A over binary word
   occurrence on a fixed vocabulary; P_H from held-out pre-ChatGPT humans (not the shared sample), P_A from all
   AI twins; a by maximum likelihood (grid), bootstrap CIs within month.
3) Robustness: pre-ChatGPT false-positive rates by length band, star rating, verified status; correlation with
   rating and log length; Cohen's kappa between detectors.
4) RQ-A3: corrected post-ChatGPT share by verified status, length band, rating and returning reviewer
   (reviewer had a 30+ word review before 30 Nov 2022 anywhere in the corpus).
Outputs: results/a16_*.csv|json|png
"""
import gzip, json, re, sys
from collections import Counter
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(2026)
ev = json.load(open("results/a/a14_detector_eval.json"))
s = pd.read_parquet("results/a/a15_scores_shared.parquet")
s = s[~s.in_training].reset_index(drop=True)
s["post"] = s.post_chatgpt.astype(bool); w_all = s.sample_weight.values
s["len_band"] = pd.cut(s.n_words, [29, 60, 150, 10_000], labels=["30-60", "61-150", "150+"])

own = ev["own_1pct_threshold"]
FLAGS = {"A": s.flag_A.values,
         "fakespot@0.5": (s.p_fakespot >= .5).values, "hc3@0.5": (s.p_hc3 >= .5).values,
         "fakespot@1%FPR": (s.p_fakespot >= own["fakespot"]).values, "hc3@1%FPR": (s.p_hc3 >= own["hc3"]).values}

# sensitivity on unseen families: list of per-twin hits to bootstrap from
def tpr_hits(name):
    if name == "A":
        lofo = ev["A_leave_one_family_out"]
        return [np.r_[np.ones(round(v["tpr_at_threshold"] * v["n_ai"])), np.zeros(v["n_ai"] - round(v["tpr_at_threshold"] * v["n_ai"]))] for v in lofo.values()]
    det, key = name.split("@"); k = "at_0_5" if key == "0.5" else "at_own_1pct"
    return [np.r_[np.ones(round(v[k]["tpr_at_threshold"] * v[k]["n_ai"])), np.zeros(v[k]["n_ai"] - round(v[k]["tpr_at_threshold"] * v[k]["n_ai"]))]
            for f, v in ev[det].items() if f in ("Qwen", "Llama", "GPT", "Claude")]   # per family; TPR = equal-weight family mean

def wmean(f, w): return (f * w).sum() / w.sum()
def rg(p, fpr, tpr): return np.clip((p - fpr) / max(tpr - fpr, 1e-6), 0, 1)

pre = ~s.post.values; months = sorted(s.month.unique()); midx = {m: np.where(s.month.values == m)[0] for m in months}
pre_idx = np.where(pre)[0]
summary, monthly = {}, []
for name, f in FLAGS.items():
    f = f.astype(float); hits = tpr_hits(name)
    FPR, TPR = wmean(f[pre], w_all[pre]), np.mean([h.mean() for h in hits])
    p_post = wmean(f[~pre], w_all[~pre])
    bs_fpr = np.array([wmean(f[i], w_all[i]) for i in (rng.choice(pre_idx, len(pre_idx)) for _ in range(B))])
    bs_tpr = np.array([np.mean([rng.choice(h, len(h)).mean() for h in hits]) for _ in range(B)])
    post_idx = np.where(~pre)[0]
    bs_post = np.array([wmean(f[i], w_all[i]) for i in (rng.choice(post_idx, len(post_idx)) for _ in range(B))])
    bs_pi = np.clip((bs_post - bs_fpr) / np.maximum(bs_tpr - bs_fpr, 1e-6), 0, 1)
    summary[name] = dict(placebo_fpr=FPR, tpr_unseen=TPR, post_flag_rate=p_post, corrected_post_share=float(rg(p_post, FPR, TPR)),
                         corrected_post_ci=[float(np.quantile(bs_pi, .025)), float(np.quantile(bs_pi, .975))],
                         corr_rating_pre=float(np.corrcoef(f[pre], s.rating.values[pre])[0, 1]),
                         corr_loglen_pre=float(np.corrcoef(f[pre], np.log(s.n_words.values[pre]))[0, 1]))
    for mth in months:
        i = midx[mth]; p = wmean(f[i], w_all[i])
        bs = np.array([wmean(f[j], w_all[j]) for j in (rng.choice(i, len(i)) for _ in range(B))])
        pis = np.clip((bs - bs_fpr) / np.maximum(bs_tpr - bs_fpr, 1e-6), 0, 1)
        monthly.append(dict(detector=name, month=mth, n=len(i), flag_rate=p, corrected=float(rg(p, FPR, TPR)),
                            ci_lo=float(np.quantile(pis, .025)), ci_hi=float(np.quantile(pis, .975))))
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary[name].items()}, flush=True)
monthly = pd.DataFrame(monthly); monthly.to_csv("results/a/a16_monthly_corrected.csv", index=False)

# ---------- mixture estimate (Liang et al.) ----------
tokre = re.compile(r"[a-z']+")
def bag(t): return set(tokre.findall(t.lower()))
pools = pd.read_parquet("data/a/final_pools.parquet")
hum_ref = pools[pools.split.isin(["calib_human", "test_human"])].text.tolist()
import glob
ai_ref = pd.concat([pd.read_parquet(f) for f in glob.glob("data/a/ai_final_*.parquet")] + [pd.read_parquet(f"data/a/ai_{t}.parquet") for t in ["qwen", "smol", "phi"]]).text.astype(str).tolist()
ch, ca = Counter(), Counter()
for t in hum_ref: ch.update(bag(t))
for t in ai_ref: ca.update(bag(t))
vocab = [w for w in set(ch) | set(ca) if ch[w] + ca[w] >= 30]
vi = {w: k for k, w in enumerate(vocab)}
ph = np.array([(ch[w] + 1) / (len(hum_ref) + 2) for w in vocab]); pa = np.array([(ca[w] + 1) / (len(ai_ref) + 2) for w in vocab])
lh1, lh0, la1, la0 = np.log(ph), np.log1p(-ph), np.log(pa), np.log1p(-pa)
base_h, base_a = lh0.sum(), la0.sum()
def loglik(texts):
    LH, LA = np.empty(len(texts)), np.empty(len(texts))
    for n, t in enumerate(texts):
        idx = [vi[w] for w in bag(t) if w in vi]
        LH[n] = base_h + (lh1[idx] - lh0[idx]).sum(); LA[n] = base_a + (la1[idx] - la0[idx]).sum()
    return LH, LA
s_text = pd.read_parquet("data/sample.parquet", columns=["review_id", "text"])
s = s.merge(s_text, on="review_id", how="left")
LH, LA = loglik(s.text.values); d = np.clip(LA - LH, -50, 50); r = np.exp(d)   # likelihood ratio P_A/P_H per review
grid = np.linspace(0, 0.5, 501)
def alpha_hat(rr, ww):
    ll = [(ww * np.log1p(a * (rr - 1))).sum() for a in grid]
    return grid[int(np.argmax(ll))]
mix = []
for mth in months:
    i = midx[mth]; a = alpha_hat(r[i], w_all[i])
    bs = [alpha_hat(r[j], w_all[j]) for j in (rng.choice(i, len(i)) for _ in range(min(B, 300)))]
    mix.append(dict(month=mth, alpha=a, ci_lo=float(np.quantile(bs, .025)), ci_hi=float(np.quantile(bs, .975))))
mix = pd.DataFrame(mix); mix.to_csv("results/a/a16_monthly_mixture.csv", index=False)
summary["mixture"] = dict(vocab_size=len(vocab), n_human_ref=len(hum_ref), n_ai_ref=len(ai_ref),
                          alpha_pre=float(alpha_hat(r[pre], w_all[pre])), alpha_post=float(alpha_hat(r[~pre], w_all[~pre])))
summary["mixture"]["alpha_post_minus_pre"] = summary["mixture"]["alpha_post"] - summary["mixture"]["alpha_pre"]
print("mixture", summary["mixture"], flush=True)

# ---------- robustness ----------
rob = []
for name in ["A", "fakespot@0.5", "hc3@0.5", "fakespot@1%FPR", "hc3@1%FPR"]:
    f = FLAGS[name].astype(float)
    for var in ["len_band", "rating", "verified_purchase"]:
        for lev, g in s[pre].groupby(var, observed=True):
            i = g.index.values
            rob.append(dict(detector=name, variable=var, level=str(lev), n=len(i), fpr=wmean(f[i], w_all[i])))
pd.DataFrame(rob).to_csv("results/a/a16_robustness_fpr.csv", index=False)
kap = {f"{a}~{b}": float(cohen_kappa_score(FLAGS[a], FLAGS[b])) for a, b in [("A", "fakespot@0.5"), ("A", "hc3@0.5"), ("fakespot@0.5", "hc3@0.5")]}
summary["kappa"] = kap

# ---------- RQ-A3: drivers ----------
uids = set(s.user_id); prev = set()
lo = pd.Timestamp("2021-01-01", tz="UTC").value // 10**6; hi = pd.Timestamp("2022-11-30", tz="UTC").value // 10**6
with gzip.open("data/raw/Beauty_and_Personal_Care.jsonl.gz", "rt") as fh:
    for line in fh:
        if '"user_id"' not in line: continue
        dd = json.loads(line)
        if dd["user_id"] in uids and lo <= dd["timestamp"] < hi and len((dd.get("text") or "").split()) >= 30: prev.add(dd["user_id"])
s["returning"] = s.user_id.isin(prev)
drv = []
f = FLAGS["A"].astype(float); FPR, TPR = summary["A"]["placebo_fpr"], summary["A"]["tpr_unseen"]
for var in ["verified_purchase", "len_band", "rating", "returning"]:
    for lev, g in s.groupby(var, observed=True):
        gp, gq = g[g.post], g[~g.post]
        if len(gp) < 50: continue
        fpr_g = wmean(f[gq.index], w_all[gq.index]) if len(gq) >= 200 else FPR
        p = wmean(f[gp.index], w_all[gp.index])
        drv.append(dict(variable=var, level=str(lev), n_post=len(gp), post_flag_rate=p, group_placebo_fpr=fpr_g,
                        corrected_post_share=float(rg(p, fpr_g, TPR))))
pd.DataFrame(drv).to_csv("results/a/a16_drivers_A.csv", index=False)
json.dump(summary, open("results/a/a16_summary.json", "w"), indent=2, default=float)

# ---------- figure ----------
fig, ax = plt.subplots(figsize=(10, 4.8))
for name, c in [("A", "#1f4e79"), ("fakespot@0.5", "#c0504d"), ("hc3@0.5", "#9bbb59")]:
    g = monthly[monthly.detector == name]; x = pd.to_datetime(g.month)
    ax.plot(x, g.corrected * 100, marker="o", ms=3, color=c, label={"A": "Our detector (corrected)", "fakespot@0.5": "Fakespot (corrected)", "hc3@0.5": "HC3 (corrected)"}[name])
    if name == "A": ax.fill_between(x, g.ci_lo * 100, g.ci_hi * 100, color=c, alpha=.15, label="95% CI (ours)")
ax.plot(pd.to_datetime(mix.month), mix.alpha * 100, ls="--", color="#7f7f7f", label="Corpus-level mixture estimate")
ax.axvline(pd.Timestamp("2022-11-30"), color="k", lw=1); ax.text(pd.Timestamp("2022-12-05"), ax.get_ylim()[1] * .92, "ChatGPT release", fontsize=9)
ax.set_ylabel("Estimated AI-written share (%)"); ax.set_title("Estimated share of AI-written reviews, Amazon Beauty & Personal Care")
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig("results/a/a16_prevalence.png", dpi=200)
print("A16_DONE", flush=True)
