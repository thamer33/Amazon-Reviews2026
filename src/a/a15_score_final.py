"""Score the shared sample (54,448 reviews of 30+ words) and the 2026 snapshot with the final
calibrated detector, next to Thamer's Fakespot and HC3 scores (shared sample) and the a10
Fakespot/HC3 scores (snapshot).

Outputs:
  results/a15_scores_shared.parquet   review_id, p_A (raw), p_A_cal (isotonic), flag_A (>= threshold), p_fakespot, p_hc3, ...
  results/a15_scores_snapshot.xlsx    snapshot with the new detector added
  results/a15_handoff_for_B.csv       one row per review_id: A score, calibrated score, flag, Fakespot, HC3
"""
import pickle
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

dev = "mps" if torch.backends.mps.is_available() else "cpu"
P = "data/a/models/a_detector_final"
tok = AutoTokenizer.from_pretrained(P); m = AutoModelForSequenceClassification.from_pretrained(P).to(dev).eval()
cal = pickle.load(open(f"{P}/calibration.pkl", "rb")); iso, thr = cal["isotonic"], cal["threshold"]

def score(texts, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(list(texts[i:i + bs]), truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            out.append(torch.softmax(m(**enc).logits.float(), -1)[:, 1].cpu().numpy())
            if i % 6400 == 0: print(f"  {i}/{len(texts)}", flush=True)
    return np.concatenate(out)

REPO = "."
s = pd.read_parquet(f"{REPO}/data/sample.parquet")
s["n_words"] = s.text.str.split().str.len(); s = s[s.n_words >= 30].copy()
for d in ["fakespot", "hc3"]:
    s = s.merge(pd.read_parquet(f"{REPO}/results/scores/b_scores_{d}.parquet").rename(columns={"ai_score": f"p_{d}"}), on="review_id")
# reviews that the final detector saw (pilot pools) must not count; the new pools exclude the shared sample by construction
tr = pd.concat([pd.read_parquet("data/a/train_pool.parquet"), pd.read_parquet("data/a/heldout_pool.parquet")])
s["in_training"] = (s.user_id + "|" + s.parent_asin + "|" + s.text).isin(set(tr.user_id + "|" + tr.parent_asin + "|" + tr.text))
print("shared sample:", len(s), "| overlap with pilot pools:", int(s.in_training.sum()), flush=True)
s["p_A"] = score(s.text.values); s["p_A_cal"] = iso.predict(s.p_A); s["flag_A"] = s.p_A >= thr
s.drop(columns=["text", "title"], errors="ignore").to_parquet("results/a/a15_scores_shared.parquet", index=False)
s[["review_id", "p_A", "p_A_cal", "flag_A", "p_fakespot", "p_hc3", "in_training"]].to_csv("results/a/a15_handoff_for_B.csv", index=False)

z = pd.read_excel("results/a/a10_snapshot_scores.xlsx")
z["p_A_final"] = score(z.review_text.astype(str).values); z["p_A_final_cal"] = iso.predict(z.p_A_final); z["flag_A_final"] = z.p_A_final >= thr
z.to_excel("results/a/a15_scores_snapshot.xlsx", index=False)
print("snapshot flagged by final A:", int(z.flag_A_final.sum()), "/", len(z), flush=True)
print("A15_DONE", flush=True)
