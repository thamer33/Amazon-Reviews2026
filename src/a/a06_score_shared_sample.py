"""Score Thamer's shared main sample (54,448 reviews of 30+ words) with A's
pilot detector and compare with his Fakespot and HC3 scores on identical reviews.

Inputs (from the shared repository Amazon-Reviews2026, rebuilt locally with seed 42):
  ../Amazon-Reviews2026/data/sample.parquet
  ../Amazon-Reviews2026/results/scores/b_scores_{fakespot,hc3}.parquet
Outputs: results/a06_*.{parquet,csv,json,png}
"""
import json
import numpy as np, pandas as pd, torch
from sklearn.metrics import cohen_kappa_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

REPO = "."
dev = "mps" if torch.backends.mps.is_available() else "cpu"
s = pd.read_parquet(f"{REPO}/data/sample.parquet")
s["n_words"] = s.text.str.split().str.len()
s = s[s.n_words >= 30].copy()
fk = pd.read_parquet(f"{REPO}/results/scores/b_scores_fakespot.parquet").rename(columns={"ai_score": "p_fakespot"})
hc = pd.read_parquet(f"{REPO}/results/scores/b_scores_hc3.parquet").rename(columns={"ai_score": "p_hc3"})
s = s.merge(fk, on="review_id", how="inner").merge(hc, on="review_id", how="inner")
print("reviews matched to Thamer's scores:", len(s))

# reviews used to train A's pilot detector must not count in the placebo
tr = pd.concat([pd.read_parquet("data/a/train_pool.parquet"), pd.read_parquet("data/a/heldout_pool.parquet")])
key = lambda d: d.user_id + "|" + d.parent_asin + "|" + d.text
s["in_training"] = key(s).isin(set(key(tr)))
print("overlap with A's training/held-out reviews:", int(s.in_training.sum()))

from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("data/a/models/a_detector_pilot")
m = AutoModelForSequenceClassification.from_pretrained("data/a/models/a_detector_pilot").to(dev).eval()
s = s.assign(_len=s.text.str.len()).sort_values("_len")
out = []
with torch.no_grad():
    texts = list(s.text)
    for i in range(0, len(texts), 64):
        enc = tok(texts[i:i+64], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
        out.append(torch.softmax(m(**enc).logits.float(), -1)[:, 1].cpu().numpy())
        if i % 6400 == 0: print("scored", i, flush=True)
s["p_A"] = np.concatenate(out)
s.sort_values("review_id")[["review_id", "p_A"]].to_parquet("results/a/a06_scores_A_shared_sample.parquet", index=False)

ev = s[~s.in_training]
pre = ~ev.post_chatgpt
ev_res = json.load(open("results/a/a04_detector_eval.json"))
TPR = {"A": ev_res["A_finetuned_roberta"]["unseen_family"]["tpr_at_0_5"],
       "fakespot": ev_res["fakespot"]["unseen_family"]["tpr_at_0_5"], "hc3": ev_res["hc3"]["unseen_family"]["tpr_at_0_5"]}
summ, rows = {}, []
w = ev.sample_weight
for d in ["A", "fakespot", "hc3"]:
    f = (ev[f"p_{d}"] >= .5).astype(float)
    fpr = np.average(f[pre], weights=w[pre]); post = np.average(f[~pre], weights=w[~pre])
    rg = lambda p: max(0.0, (p - fpr) / (TPR[d] - fpr))
    summ[d] = dict(placebo_flag_rate=fpr, post_flag_rate=post, corrected_post_share=rg(post),
                   corr_with_rating_pre=float(np.corrcoef(ev.loc[pre, f"p_{d}"], ev.loc[pre, "rating"])[0, 1]),
                   corr_with_length_pre=float(np.corrcoef(ev.loc[pre, f"p_{d}"], np.log(ev.loc[pre, "n_words"]))[0, 1]))
    rng = np.random.default_rng(42)
    for mth, g in ev.assign(f=f).groupby("month"):
        fv = g.f.values; b = rng.choice(fv, size=(1000, len(fv))).mean(1)
        rows.append(dict(detector=d, month=mth, n=len(fv), flagged=fv.mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5),
                         corrected=rg(fv.mean()), corr_lo=rg(np.percentile(b, 2.5)), corr_hi=rg(np.percentile(b, 97.5))))
F = {d: (ev[f"p_{d}"] >= .5).astype(int) for d in ["A", "fakespot", "hc3"]}
summ["kappa"] = {"A~fakespot": cohen_kappa_score(F["A"], F["fakespot"]), "A~hc3": cohen_kappa_score(F["A"], F["hc3"]),
                 "fakespot~hc3": cohen_kappa_score(F["fakespot"], F["hc3"])}
summ["n_scored"] = int(len(s)); summ["n_eval"] = int(len(ev))
json.dump(summ, open("results/a/a06_summary.json", "w"), indent=2, default=float)
prev = pd.DataFrame(rows); prev.to_csv("results/a/a06_monthly_prevalence.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 4.2))
for d, lab, c in [("hc3", "HC3", "#8a8a8a"), ("fakespot", "Fakespot", "#d07a1a"), ("A", "A: our detector (pilot)", "#1f5fa8")]:
    q = prev[prev.detector == d]; x = pd.to_datetime(q.month)
    ax.plot(x, q.flagged * 100, color=c, lw=2 if d == "A" else 1.4, label=lab); ax.fill_between(x, q.lo * 100, q.hi * 100, color=c, alpha=.13)
ax.axvline(pd.Timestamp("2022-11-30"), color="k", ls="--", lw=1)
ax.set_ylabel("Reviews flagged as AI (%)"); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Shared sample (54,448 reviews): monthly share flagged by each detector, 95% CI", fontsize=10.5)
ax.legend(frameon=False, loc="upper left"); fig.tight_layout(); fig.savefig("results/a/a06_monthly_flagged_shared.png", dpi=200)
print(json.dumps(summ, indent=2, default=float))
