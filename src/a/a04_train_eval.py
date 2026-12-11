"""Train the pilot detectors and evaluate them on held-out data.

Train: 1,200 pre-ChatGPT human reviews vs their AI twins (Qwen2.5-1.5B and SmolLM2-1.7B).
Test:  (a) 20% in-family hold-out; (b) unseen family: Phi-3.5-mini twins of 400 other human reviews.
Models: stylometric logistic regression; fine-tuned RoBERTa-base; Fakespot; HC3 (off-the-shelf).
"""
import json, re, string
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

dev = "mps" if torch.backends.mps.is_available() else "cpu"
rng = np.random.default_rng(0)

def clean_ai(t):
    t = re.sub(r"^(\*\*)?(review|title)[:\*]*\s*", "", t.strip(), flags=re.I)
    return t.strip().strip('"').strip()

def ok(t, hw):  # quality filter: no refusals/meta talk, length within 50% of target
    w = len(t.split())
    bad = re.search(r"\b(as an ai|i'm sorry|i cannot|language model|here is|here's (a|an|the))\b", t, re.I)
    return (not bad) and 0.5 * hw <= w <= 1.5 * hw + 20

human_tr = pd.read_parquet("data/a/train_pool.parquet")
human_ho = pd.read_parquet("data/a/heldout_pool.parquet")
ai = pd.concat([pd.read_parquet(f"data/a/ai_{g}.parquet") for g in ["qwen", "smol"]])
ai_ho = pd.read_parquet("data/a/ai_phi.parquet")
for d in (ai, ai_ho):
    d["text"] = d.text.map(clean_ai)
    d["keep"] = [ok(t, hw) for t, hw in zip(d.text, d.human_words)]
gen_stats = pd.concat([ai, ai_ho]).groupby(["generator", "mode"]).keep.agg(["size", "mean"]).round(3)
ai, ai_ho = ai[ai.keep], ai_ho[ai_ho.keep]

H = human_tr[["rid", "text"]].assign(y=0, src="human")
A = ai[["human_id", "text", "generator", "mode"]].rename(columns={"human_id": "rid"}).assign(y=1, src="ai")
# split by human id so a human review and its twin land on the same side
ids = H.rid.unique(); rng.shuffle(ids); test_ids = set(ids[: int(0.2 * len(ids))])
data = pd.concat([H, A]); data["test"] = data.rid.isin(test_ids)
tr, te_in = data[~data.test], data[data.test]
te_out = pd.concat([human_ho[["rid", "text"]].assign(y=0, src="human"),
                    ai_ho[["human_id", "text", "mode"]].rename(columns={"human_id": "rid"}).assign(y=1, src="ai")])

FW = "the a an and or but i it is was this that to of for in on my with have has be are as at so very not".split()
def stylo(texts):
    out = []
    for t in texts:
        w = t.split(); n = max(len(w), 1); lw = [x.lower().strip(string.punctuation) for x in w]
        sents = max(len(re.findall(r"[.!?]+", t)), 1)
        win = 30; mattr = np.mean([len(set(lw[i:i+win])) / win for i in range(0, max(n - win, 0) + 1)]) if n >= win else len(set(lw)) / n
        out.append([np.log(n), mattr, n / sents, np.mean([len(x) for x in w]),
                    t.count(",") / n, t.count("!") / n, sum(c.isupper() for c in t) / max(len(t), 1),
                    sum(x == "i" for x in lw) / n, t.count("\n") / n, (t.count("—") + t.count("-")) / n]
                   + [lw.count(f) / n for f in FW])
    return np.array(out)

res = {}
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)).fit(stylo(tr.text), tr.y)
for name, te in [("in_family", te_in), ("unseen_family", te_out)]:
    p = lr.predict_proba(stylo(te.text))[:, 1]
    res.setdefault("stylometric_lr", {})[name] = dict(auroc=roc_auc_score(te.y, p), f1=f1_score(te.y, p > .5))

def batches(x, b=32):
    for i in range(0, len(x), b): yield x[i:i+b]

def score(model, tok, texts, ai_idx):
    model.eval(); out = []
    with torch.no_grad():
        for b in batches(list(texts)):
            enc = tok(b, truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            out.append(torch.softmax(model(**enc).logits.float(), -1)[:, ai_idx].cpu().numpy())
    return np.concatenate(out)

# fine-tune RoBERTa-base
tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
m = AutoModelForSequenceClassification.from_pretrained("FacebookAI/roberta-base", num_labels=2).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=0.01)
trs = tr.sample(frac=1, random_state=1)
for ep in range(2):
    m.train(); tot = 0
    for i in range(0, len(trs), 8):
        b = trs.iloc[i:i+8]
        enc = tok(list(b.text), truncation=True, max_length=192, padding=True, return_tensors="pt").to(dev)
        loss = m(**enc, labels=torch.tensor(b.y.values).to(dev)).loss
        loss.backward(); opt.step(); opt.zero_grad(); tot += loss.item()
        if dev == 'mps' and i % 400 == 0: torch.mps.empty_cache()
    print(f"epoch {ep+1} loss {tot / (len(trs) / 8):.4f}", flush=True)
m.save_pretrained("data/a/models/a_detector_pilot"); tok.save_pretrained("data/a/models/a_detector_pilot")
DET = {"A_finetuned_roberta": (m, tok, 1)}
for name, mid in [("fakespot", "fakespot-ai/roberta-base-ai-text-detection-v1"),
                  ("hc3", "Hello-SimpleAI/chatgpt-detector-roberta")]:
    t2 = AutoTokenizer.from_pretrained(mid); m2 = AutoModelForSequenceClassification.from_pretrained(mid).to(dev)
    lab = {v.lower(): k for k, v in m2.config.id2label.items()}
    ai_idx = next((lab[k] for k in lab if k in ("ai", "chatgpt", "fake", "machine", "label_1", "generated")), 1)
    print(name, "labels:", m2.config.id2label, "-> AI index", ai_idx)
    DET[name] = (m2, t2, ai_idx)

human_val = te_in[te_in.y == 0]
for name, (mdl, tk, idx) in DET.items():
    thr = None
    for split, te in [("in_family", te_in), ("unseen_family", te_out)]:
        p = score(mdl, tk, te.text, idx)
        r = dict(auroc=roc_auc_score(te.y, p), f1_at_0_5=f1_score(te.y, p >= .5),
                 tpr_at_0_5=float((p[te.y.values == 1] >= .5).mean()), fpr_at_0_5=float((p[te.y.values == 0] >= .5).mean()))
        if split == "unseen_family" and "mode" in te:
            for md in ["scratch", "rewrite", "notes"]:
                mask = (te["mode"] == md).values
                r[f"tpr_{md}"] = float((p[mask] >= .5).mean()) if mask.any() else None
        res.setdefault(name, {})[split] = r
json.dump(res, open("results/a/a04_detector_eval.json", "w"), indent=2, default=float)
gen_stats.to_csv("results/a/a04_generation_quality.csv")
print(json.dumps(res, indent=2, default=float))
