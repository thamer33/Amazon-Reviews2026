"""Score the pilot evaluation sample with all detectors, run the pre-ChatGPT
placebo, and estimate monthly prevalence (raw and Rogan-Gladen corrected) with
bootstrap 95% CIs. Sample weights are applied within month (equal-size strata)."""
import json
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification

dev = "mps" if torch.backends.mps.is_available() else "cpu"
ev = pd.read_parquet("data/a/eval_sample.parquet")
# pilot: cap at 1,000 reviews per month to keep scoring under an hour
ev = ev.groupby("month", group_keys=False).apply(lambda g: g.sample(n=min(len(g), 1000), random_state=42)).reset_index(drop=True)
ev["_len"] = ev.text.str.len(); ev = ev.sort_values("_len").reset_index(drop=True)  # length-sorted batches = less padding
DET = {"A_finetuned_roberta": ("data/a/models/a_detector_pilot", 1),
       "fakespot": ("fakespot-ai/roberta-base-ai-text-detection-v1", None),
       "hc3": ("Hello-SimpleAI/chatgpt-detector-roberta", None)}
evalres = json.load(open("results/a/a04_detector_eval.json"))

def ai_index(m):
    lab = {v.lower(): k for k, v in m.config.id2label.items()}
    return next((lab[k] for k in lab if k in ("ai", "chatgpt", "fake", "machine", "label_1", "generated")), 1)

import os
SCORED = "results/a/a05_scored_sample.parquet"
for name, (mid, idx) in ({} if os.path.exists(SCORED) else DET).items():
    col = f"p_{name}"
    tok = AutoTokenizer.from_pretrained(mid); m = AutoModelForSequenceClassification.from_pretrained(mid).to(dev).eval()
    idx = ai_index(m) if idx is None else idx
    texts = list(ev.text); out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i+64], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            out.append(torch.softmax(m(**enc).logits.float(), -1)[:, idx].cpu().numpy())
            if i % 6400 == 0 or i + 64 >= len(texts): print(name, i, flush=True)
    ev[col] = np.concatenate(out)
    del m; torch.mps.empty_cache() if dev == "mps" else None
if os.path.exists(SCORED): ev = pd.read_parquet(SCORED)
else: ev.to_parquet(SCORED, index=False)
# month column is dropped by groupby-apply in pandas 3; rebuild it from the timestamp
ev["month"] = pd.to_datetime(ev.timestamp, unit="ms", utc=True).dt.strftime("%Y-%m")

rng = np.random.default_rng(42)
rows, summary = [], {}
for name in DET:
    flag = (ev[f"p_{name}"] >= .5).astype(float)
    pre = ev.period == "pre"
    fpr = flag[pre].mean()                       # placebo: pre-ChatGPT reviews are human
    tpr = evalres[name]["unseen_family"]["tpr_at_0_5"]  # sensitivity on unseen LLM family
    summary[name] = dict(placebo_flag_rate=fpr, tpr_unseen=tpr,
                         post_flag_rate=flag[~pre].mean(),
                         corr_with_rating_pre=float(np.corrcoef(ev.loc[pre, f"p_{name}"], ev.loc[pre, "rating"])[0, 1]))
    for mth, g in ev.assign(f=flag).groupby("month"):
        f = g.f.values
        boots = rng.choice(f, size=(1000, len(f))).mean(1)
        rg = lambda p: np.clip((p - fpr) / (tpr - fpr), 0, 1) if tpr > fpr else np.nan
        rows.append(dict(detector=name, month=mth, n=len(f), flagged=f.mean(),
                         lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5),
                         corrected=rg(f.mean()), corr_lo=rg(np.percentile(boots, 2.5)), corr_hi=rg(np.percentile(boots, 97.5))))
prev = pd.DataFrame(rows); prev.to_csv("results/a/a05_monthly_prevalence.csv", index=False)
json.dump(summary, open("results/a/a05_summary.json", "w"), indent=2, default=float)

# agreement between detectors
from sklearn.metrics import cohen_kappa_score
F = {n: (ev[f"p_{n}"] >= .5).astype(int) for n in DET}
kap = {f"{a}~{b}": cohen_kappa_score(F[a], F[b]) for i, a in enumerate(DET) for b in list(DET)[i+1:]}
json.dump(kap, open("results/a/a05_kappa.json", "w"), indent=2)

fig, ax = plt.subplots(figsize=(9, 4.2))
for name, c in zip(DET, ["#1f5fa8", "#d07a1a", "#6a6a6a"]):
    d = prev[prev.detector == name]; x = pd.to_datetime(d.month)
    ax.plot(x, d.flagged * 100, color=c, label=name.replace("_", " "))
    ax.fill_between(x, d.lo * 100, d.hi * 100, color=c, alpha=.15)
ax.axvline(pd.Timestamp("2022-11-30"), color="k", ls="--", lw=1); ax.text(pd.Timestamp("2022-12-10"), ax.get_ylim()[1] * .92, "ChatGPT release", fontsize=9)
ax.set_ylabel("Reviews flagged as AI (%)"); ax.set_title("Pilot: monthly share flagged (score >= 0.5), 95% bootstrap CI")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig("results/a/a05_monthly_flagged.png", dpi=200)
print(json.dumps(summary, indent=2, default=float)); print(kap)
