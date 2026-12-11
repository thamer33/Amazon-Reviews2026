"""Zero-shot detector: analytic Fast-DetectGPT (Bao et al., ICLR 2024) with a small local model.

Criterion per text: (sum_t log q(x_t) - sum_t mu_t) / sqrt(sum_t var_t), where mu_t and var_t are the
mean and variance of log q under the model's own next-token distribution (sampling = scoring model).
Higher = more machine-like. Model: Qwen2.5-1.5B-Instruct (already cached). Needs no training data.

Scored: a 5,000-review subsample of the shared sample (2,500 pre / 2,500 post ChatGPT, seed 2026),
1,000 calibration humans (threshold at 1% FPR), the 1,300 test humans and every AI twin.
Outputs: results/a17_fastdetectgpt_scores.parquet, results/a17_fastdetectgpt.json
"""
import json, glob, re
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoTokenizer, AutoModelForCausalLM

dev = "mps" if torch.backends.mps.is_available() else "cpu"
MID = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MID); m = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float16).to(dev).eval()

def crit(texts, bs=4):
    # length-sorted small batches; vocab is 151k, so full-precision (b, L, V) tensors must stay small on a 16 GB Mac
    texts = list(texts); order = np.argsort([len(t) for t in texts]); res = np.empty(len(texts))
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        with torch.no_grad():
            lp = torch.log_softmax(m(**enc).logits[:, :-1].float(), -1)
            lab = enc.input_ids[:, 1:]; mask = enc.attention_mask[:, 1:].float()
            ll = lp.gather(-1, lab.unsqueeze(-1)).squeeze(-1)
            p = lp.exp(); mu = (p * lp).sum(-1); e2 = (p * lp * lp).sum(-1); del p, lp
            var = e2 - mu.pow(2)
            c = ((ll - mu) * mask).sum(1) / ((var * mask).sum(1).clamp_min(1e-6)).sqrt()
        res[idx] = c.cpu().numpy()
        if i % 800 == 0: print(f"  {i}/{len(texts)}", flush=True); torch.mps.empty_cache() if dev == "mps" else None
    return res
tok.padding_side = "right"
if tok.pad_token is None: tok.pad_token = tok.eos_token

s = pd.read_parquet("data/sample.parquet")
s = s[s.text.str.split().str.len() >= 30]
sub = pd.concat([g.sample(n=2500, random_state=2026) for _, g in s.groupby("post_chatgpt")])
pools = pd.read_parquet("data/a/final_pools.parquet")
cal = pools[pools.split == "calib_human"].sample(n=1000, random_state=1)
th = pools[pools.split.isin(["twin_test", "test_human"])]
ai = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/a/ai_final_*.parquet"))], ignore_index=True)
ai["text"] = ai.text.map(lambda t: re.sub(r"^(\*\*)?(review|title)[:\*]*\s*", "", str(t).strip(), flags=re.I).strip().strip('"'))

parts = [sub.assign(set="shared_sample", y=np.nan, generator="")[["review_id", "text", "set", "y", "generator", "post_chatgpt", "sample_weight", "rating"]],
         cal.assign(set="calib_human", y=0, review_id=cal.hid, generator="")[["review_id", "text", "set", "y", "generator"]],
         th.assign(set="test_human", y=0, review_id=th.hid, generator="")[["review_id", "text", "set", "y", "generator"]],
         ai.assign(set="ai_twin", y=1, review_id=ai.human_id)[["review_id", "text", "set", "y", "generator", "mode"]]]
d = pd.concat(parts, ignore_index=True)
print("texts to score:", len(d), d.set.value_counts().to_dict(), flush=True)
d["fdg"] = crit(d.text.values); d["review_id"] = d.review_id.astype(str); d.to_pickle("results/a/a17_scores_backup.pkl")
d.to_parquet("results/a/a17_fastdetectgpt_scores.parquet", index=False)

thr = float(np.quantile(d[d.set == "calib_human"].fdg, 0.99))
res = dict(model=MID, threshold_1pct_fpr_calib=thr)
h = d[d.set == "test_human"].fdg.values
for g, a in d[d.set == "ai_twin"].groupby("generator"):
    y = np.r_[np.zeros(len(h)), np.ones(len(a))]; p = np.r_[h, a.fdg.values]
    fpr, tpr, _ = roc_curve(y, p)
    res.setdefault("by_generator", {})[g] = dict(n_ai=len(a), auroc=roc_auc_score(y, p), tpr_at_1pct_fpr=float(np.interp(0.01, fpr, tpr)),
        tpr_at_threshold=float((a.fdg >= thr).mean()),
        recall_by_mode={md: float((x.fdg >= thr).mean()) for md, x in a.groupby("mode")})
res["test_human_fpr_at_threshold"] = float((h >= thr).mean())
ss = d[d.set == "shared_sample"]
for post, g in ss.groupby("post_chatgpt"):
    w = g.sample_weight.values; f = (g.fdg.values >= thr)
    res[f"shared_flag_rate_{'post' if post else 'pre'}"] = float((w * f).sum() / w.sum())
res["corr_with_rating_pre"] = float(np.corrcoef(ss[~ss.post_chatgpt.astype(bool)].fdg, ss[~ss.post_chatgpt.astype(bool)].rating)[0, 1])
json.dump(res, open("results/a/a17_fastdetectgpt.json", "w"), indent=2, default=float)
print(json.dumps(res, indent=2, default=float))
