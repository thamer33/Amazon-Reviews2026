"""Score the 2026 Amazon snapshot (amazon_snapshot_filled.xlsx) with A's pilot detector,
Fakespot and HC3. Flag = score >= 0.5. Output: results/a10_snapshot_scores.xlsx"""
import json, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
dev = "mps" if torch.backends.mps.is_available() else "cpu"
d = pd.read_excel("amazon_snapshot_filled.xlsx")
texts = list(d.review_text.astype(str))
M = {"A": "data/a/models/a_detector_pilot", "fakespot": "fakespot-ai/roberta-base-ai-text-detection-v1",
     "hc3": "Hello-SimpleAI/chatgpt-detector-roberta"}
def ai_idx(m):
    lab = {v.lower(): k for k, v in m.config.id2label.items()}
    return next((lab[k] for k in lab if k in ("ai", "chatgpt", "fake", "machine", "label_1", "generated")), 1)
for name, path in M.items():
    tok = AutoTokenizer.from_pretrained(path); m = AutoModelForSequenceClassification.from_pretrained(path).to(dev).eval()
    j = ai_idx(m); out = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            enc = tok(texts[i:i+16], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            out.append(torch.softmax(m(**enc).logits.float(), -1)[:, j].cpu().numpy())
    d[f"p_{name}"] = np.concatenate(out); d[f"flag_{name}"] = d[f"p_{name}"] >= 0.5
d["n_words"] = d.review_text.astype(str).str.split().str.len()
d.to_excel("results/a/a10_snapshot_scores.xlsx", index=False)
pl = json.load(open("results/a/a06_summary.json"))
for n in M:
    k = int(d[f"flag_{n}"].sum())
    print(f"{n:9s} flagged {k}/{len(d)} = {k/len(d):.1%}  (Amazon pre-ChatGPT false-alarm rate {pl[n]['placebo_flag_rate']:.1%})")
print("flagged by all three:", int((d.flag_A & d.flag_fakespot & d.flag_hc3).sum()),
      "| by A and Fakespot:", int((d.flag_A & d.flag_fakespot).sum()))
print(d[d.flag_A | d.flag_fakespot][["item_id","n_words","star_rating","helpful_votes","p_A","p_fakespot","p_hc3"]].round(2).to_string())
