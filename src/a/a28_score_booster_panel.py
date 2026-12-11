"""Score B's two extra samples (built by src/s03_build_extra.py) with the final Sub-problem A detector,
using exactly the calibration and 1%-FPR threshold of a15 (main sample).

Inputs:  data/unverified.parquet, data/panel.parquet (s03), data/a/models/a_detector_final (+ calibration.pkl),
         data/a/final_pools.parquet, data/a/train_pool.parquet, data/a/heldout_pool.parquet (A's training humans)
Outputs (agreed format, CLAUDE.md section 5):
  results/scores/a_scores_unverified.parquet, a_scores_panel.parquet   review_id, a_score (calibrated), a_flag, a_in_training
  results/scores/b_scores_lama_unverified.parquet, b_scores_lama_panel.parquet   review_id, ai_score (calibrated, as b_scores_lama)
  results/a/a28_handoff_{unverified,panel}.csv   review_id, p_A (raw, as b07 uses), p_A_cal, flag_A, in_training (like a15_handoff_for_B.csv)
  results/a/a28_booster_panel_summary.json
Reviews shorter than 30 words are not scored (none are drawn by s03). a_in_training marks reviews that were
human training/calibration examples for A's detector (the pools excluded only the 148K main sample); drop them
when estimating effects with A's score.
Usage (repo root): python src/a/a28_score_booster_panel.py
"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA, RESULTS, PANEL_FILE, UNVERIFIED_FILE, CHATGPT_DATE

dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
P = DATA / "a" / "models" / "a_detector_final"
tok = AutoTokenizer.from_pretrained(P); m = AutoModelForSequenceClassification.from_pretrained(P).to(dev).eval()
cal = pickle.load(open(P / "calibration.pkl", "rb")); iso, thr = cal["isotonic"], cal["threshold"]

def score(texts, bs=32):
    order = np.argsort([len(t) for t in texts]); out = np.empty(len(texts)); t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            out[idx] = torch.softmax(m(**enc).logits.float(), -1)[:, 1].cpu().numpy()
            if i % 6400 == 0: print(f"  {i}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
    return out

pools = [pd.read_parquet(DATA / "a" / f) for f in ["final_pools.parquet", "train_pool.parquet", "heldout_pool.parquet"]]
seen = set(pd.concat([p[["user_id", "parent_asin", "text"]] for p in pools]).astype(str).agg("|".join, axis=1))
(RESULTS / "scores").mkdir(exist_ok=True); (RESULTS / "a").mkdir(exist_ok=True)
summary = {"threshold_raw": float(thr), "device": dev}
for name, f in [("unverified", UNVERIFIED_FILE), ("panel", PANEL_FILE)]:
    d = pd.read_parquet(f); d = d[d.text.astype(str).str.split().str.len() >= 30].reset_index(drop=True)
    print(name, len(d), flush=True)
    p = score(d.text.astype(str).tolist())
    key = d[["user_id", "parent_asin", "text"]].astype(str).agg("|".join, axis=1)
    a = pd.DataFrame({"review_id": d.review_id, "a_score": iso.predict(p).astype(float), "a_flag": (p >= thr).astype(int),
                      "a_in_training": key.isin(seen).astype(int)})
    a.to_parquet(RESULTS / "scores" / f"a_scores_{name}.parquet", index=False)
    a.rename(columns={"a_score": "ai_score"})[["review_id", "ai_score"]].to_parquet(RESULTS / "scores" / f"b_scores_lama_{name}.parquet", index=False)
    pd.DataFrame({"review_id": d.review_id, "p_A": p, "p_A_cal": a.a_score, "flag_A": p >= thr, "in_training": a.a_in_training.astype(bool)}) \
        .to_csv(RESULTS / "a" / f"a28_handoff_{name}.csv", index=False)
    post = pd.to_datetime(d.date if "date" in d else pd.to_datetime(d.timestamp, unit="ms")) >= pd.Timestamp(CHATGPT_DATE)
    ok = a.a_in_training == 0
    summary[name] = {"n": int(len(a)), "n_in_training": int((~ok).sum()), "flag_rate_all": float(a.a_flag.mean()),
                     "flag_rate_pre": float(a.a_flag[ok & ~post.values].mean()), "flag_rate_post": float(a.a_flag[ok & post.values].mean())}
    print(name, summary[name], flush=True)
json.dump(summary, open(RESULTS / "a" / "a28_booster_panel_summary.json", "w"), indent=1)
print("A28_DONE", flush=True)
