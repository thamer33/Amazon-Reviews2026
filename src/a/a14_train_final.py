"""Final Sub-problem A detector: train, calibrate, set the threshold, and evaluate per LLM family,
including leave-one-family-out (LOFO).

AI twins by family:
  Qwen      pilot Qwen2.5-1.5B (ai_qwen) + Qwen2.5-7B (ai_final_qwen7b)
  Llama     Llama-3.1-8B (ai_final_llama8b)
  GPT       OpenAI mini model via API (ai_final_gpt), if generated
  Claude    Anthropic Haiku model via API (ai_final_claude), if generated
  SmolLM    pilot SmolLM2-1.7B (ai_smol)            -- always in training
  TinyLlama pilot TinyLlama-1.1B (ai_phi)            -- always in training
Humans: pre-ChatGPT reviews outside the shared sample (pilot pools + data/final_pools.parquet).
New twins are split by product: 70% train, 15% calibration, 15% in-family test.
Calibration set = 3,000 calib_human + calibration twins (+ their humans): isotonic regression;
threshold = 99th percentile of the calibration humans (1% FPR).
Test humans = 1,300 test_human/twin_test reviews (never used for training or calibration).

Outputs: models/a_detector_final/ (+ calibration.pkl), results/a14_detector_eval.json, results/a14_*.csv
"""
import glob, hashlib, json, os, pickle, re, string, sys, time
import numpy as np, pandas as pd, torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(2026)
MAXLEN, BS, ACC, EPOCHS, LR = 256, 8, 2, 2, 2e-5
FAM = {"qwen": "Qwen", "qwen7b": "Qwen", "llama8b": "Llama", "gpt": "GPT", "claude": "Claude", "smol": "SmolLM", "phi": "TinyLlama"}
LOFO_FAMS = ["Qwen", "Llama", "GPT", "Claude"]

def clean_ai(t):
    t = re.sub(r"^(\*\*)?(review|title)[:\*]*\s*", "", str(t).strip(), flags=re.I)
    return t.strip().strip('"').strip()
def ok(t, hw):
    w = len(t.split())
    bad = re.search(r"\b(as an ai|i'm sorry|i cannot|language model|here is|here's (a|an|the)|sure[,!])\b|\*\*|^#|^\s*[-*•]\s", t, re.I | re.M)
    return (not bad) and 0.5 * hw <= w <= 1.5 * hw + 20 and w >= 20

def split_of(key, parts=(("train", .70), ("calib", .85), ("test", 1.0))):
    u = int(hashlib.md5(f"a14|{key}".encode()).hexdigest()[:8], 16) / 16**8
    return next(n for n, c in parts if u < c)

# ---------- AI twins ----------
ai_files = {t: f"data/a/ai_{t}.parquet" for t in ["qwen", "smol", "phi"]}
ai_files.update({t: f"data/a/ai_final_{t}.parquet" for t in ["qwen7b", "llama8b", "gpt", "claude"]})
ai_all, quality = [], {}
for tag, f in ai_files.items():
    if not os.path.exists(f): print("missing (skipped):", f); continue
    d = pd.read_parquet(f); d["generator"] = tag; d["text"] = d.text.map(clean_ai)
    d["keep"] = [ok(t, hw) for t, hw in zip(d.text, d.human_words)]
    quality[tag] = dict(generated=len(d), kept=int(d.keep.sum()))
    ai_all.append(d[d.keep])
ai = pd.concat(ai_all, ignore_index=True)
ai["family"] = ai.generator.map(FAM); ai["rid"] = ai.human_id.astype(str); ai["y"] = 1
ai["split"] = np.where(ai.generator.isin(["qwen", "smol", "phi"]), "train", [split_of(p) for p in ai.parent_asin])
fams = sorted(ai.family.unique()); print("families:", fams, quality, flush=True)

# ---------- humans ----------
pools = pd.read_parquet("data/a/final_pools.parquet")
ptr, pho = pd.read_parquet("data/a/train_pool.parquet"), pd.read_parquet("data/a/heldout_pool.parquet")
H = [pd.concat([ptr, pho]).assign(rid=lambda d: d.rid.astype(str), split="train")[["rid", "text", "parent_asin", "rating", "split"]]]
tw = pools[(pools.split == "twin_train") & pools.hid.isin(set(ai.rid))].rename(columns={"hid": "rid"})
H.append(tw.assign(split=[split_of(p) for p in tw.parent_asin])[["rid", "text", "parent_asin", "rating", "split"]])
H.append(pools[pools.split == "calib_human"].rename(columns={"hid": "rid"}).assign(split="calib")[["rid", "text", "parent_asin", "rating", "split"]])
H.append(pools[pools.split.isin(["twin_test", "test_human"])].rename(columns={"hid": "rid"}).assign(split="test_human")[["rid", "text", "parent_asin", "rating", "split"]])
hum = pd.concat(H, ignore_index=True).assign(y=0, family="human", generator="human", mode="")
cols = ["rid", "text", "rating", "y", "family", "generator", "mode", "split"]
data = pd.concat([hum[cols], ai[cols]], ignore_index=True)
test_h = data[data.split == "test_human"]; calib = data[data.split == "calib"]

def length_match(d, nb=5):
    d = d.copy(); d["bin"] = pd.qcut(np.log(d.text.str.split().str.len()), nb, labels=False, duplicates="drop"); keep = []
    for _, g in d.groupby(["bin", "rating"]):   # match human and AI sides on length band AND star rating
        h, a = g[g.y == 0], g[g.y == 1]; k = min(len(h), len(a))
        keep += [h.sample(n=k, random_state=1), a.sample(n=k, random_state=1)]
    return pd.concat(keep).drop(columns="bin")

# ---------- helpers ----------
def train_roberta(df, out=None):
    tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
    m = AutoModelForSequenceClassification.from_pretrained("FacebookAI/roberta-base", num_labels=2).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(df) / (BS * ACC))); sch = get_linear_schedule_with_warmup(opt, int(.06 * steps), steps)
    t0 = time.time()
    for ep in range(EPOCHS):
        m.train(); d = df.sample(frac=1, random_state=ep); tot = 0
        for i in range(0, len(d), BS):
            b = d.iloc[i:i + BS]
            enc = tok(list(b.text), truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
            loss = m(**enc, labels=torch.tensor(b.y.values).to(dev)).loss / ACC
            loss.backward(); tot += loss.item() * ACC
            if (i // BS + 1) % ACC == 0: opt.step(); sch.step(); opt.zero_grad()
            if i % 800 == 0 and dev == "mps": torch.mps.empty_cache()
        print(f"  epoch {ep + 1} loss {tot / (len(d) / BS):.4f} ({time.time() - t0:.0f}s)", flush=True)
    if out: m.save_pretrained(out); tok.save_pretrained(out)
    return m, tok

def score(m, tok, texts, idx=1, bs=32):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(list(texts[i:i + bs]), truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
            out.append(torch.softmax(m(**enc).logits.float(), -1)[:, idx].cpu().numpy())
    return np.concatenate(out)

def metrics(ph, pa, modes, thr):
    y = np.r_[np.zeros(len(ph)), np.ones(len(pa))]; p = np.r_[ph, pa]; fpr, tpr, _ = roc_curve(y, p)
    r = dict(n_ai=int(len(pa)), auroc=float(roc_auc_score(y, p)), tpr_at_1pct_fpr_test=float(np.interp(.01, fpr, tpr)),
             threshold=float(thr), tpr_at_threshold=float((pa >= thr).mean()), fpr_test_humans_at_threshold=float((ph >= thr).mean()),
             tpr_at_0_5=float((pa >= .5).mean()), fpr_at_0_5=float((ph >= .5).mean()))
    for md in ["scratch", "rewrite", "notes"]:
        mk = np.asarray(modes) == md
        r[f"recall_{md}_at_threshold"] = float((pa[mk] >= thr).mean()) if mk.any() else None
    return r

def off_the_shelf(mid):
    t = AutoTokenizer.from_pretrained(mid); m = AutoModelForSequenceClassification.from_pretrained(mid).to(dev)
    lab = {v.lower(): k for k, v in m.config.id2label.items()}
    return m, t, next((lab[k] for k in lab if k in ("ai", "chatgpt", "fake", "machine", "label_1", "generated")), 1)

FW = "the a an and or but i it is was this that to of for in on my with have has be are as at so very not".split()
def stylo(texts):
    out = []
    for t in texts:
        w = t.split(); n = max(len(w), 1); lw = [x.lower().strip(string.punctuation) for x in w]
        sents = max(len(re.findall(r"[.!?]+", t)), 1); win = 25
        mattr = np.mean([len(set(lw[i:i + win])) / win for i in range(0, n - win + 1)]) if n >= win else len(set(lw)) / n
        out.append([np.log(n), mattr, n / sents, np.mean([len(x) for x in w]), t.count(",") / n, t.count("!") / n,
                    sum(c.isupper() for c in t) / max(len(t), 1), sum(x == "i" for x in lw) / n, t.count("\n") / n,
                    (t.count("—") + t.count("-")) / n] + [lw.count(f) / n for f in FW])
    return np.array(out)

res = {"families": fams, "generation_quality": quality, "n_test_humans": len(test_h), "n_calib": calib.y.value_counts().to_dict()}

# ---------- main detector (all families) ----------
train = length_match(data[data.split == "train"])
res["train"] = dict(n=len(train), by_family=train.family.value_counts().to_dict())
print("main detector:", res["train"], flush=True)
m, tok = train_roberta(train, "data/a/models/a_detector_final")
p_cal = score(m, tok, calib.text.values); yc = calib.y.values
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_cal, yc)
thr = float(np.quantile(p_cal[yc == 0], .99))
pickle.dump(dict(isotonic=iso, threshold=thr), open("data/a/models/a_detector_final/calibration.pkl", "wb"))
ph = score(m, tok, test_h.text.values)
res["calibration"] = dict(threshold_raw=thr, threshold_calibrated=float(iso.predict([thr])[0]),
                          fpr_calib_humans=float((p_cal[yc == 0] >= thr).mean()), fpr_test_humans=float((ph >= thr).mean()),
                          tpr_calib_twins=float((p_cal[yc == 1] >= thr).mean()) if (yc == 1).any() else None)
te = data[(data.split == "test") & (data.y == 1)]
for f in fams:
    a = te[te.family == f]
    if len(a): res.setdefault("A_final_in_family_test", {})[f] = metrics(ph, score(m, tok, a.text.values), a["mode"].values, thr)
print(json.dumps(res["calibration"]), json.dumps(res.get("A_final_in_family_test", {}), default=float), flush=True)
json.dump(res, open("results/a/a14_detector_eval.json", "w"), indent=2, default=float)
del m; torch.mps.empty_cache() if dev == "mps" else None

# ---------- off-the-shelf and stylometric: every twin of each family vs test humans ----------
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=.5)).fit(stylo(train.text), train.y)
others = {"stylometric_lr": lambda x: lr.predict_proba(stylo(x))[:, 1]}
for name, mid in [("fakespot", "fakespot-ai/roberta-base-ai-text-detection-v1"), ("hc3", "Hello-SimpleAI/chatgpt-detector-roberta")]:
    mm, tt, ix = off_the_shelf(mid); others[name] = (lambda mm, tt, ix: (lambda x: score(mm, tt, x, ix)))(mm, tt, ix)
for name, f in others.items():
    hc = f(calib[calib.y == 0].text.values); t_own = float(np.quantile(hc, .99)); h = f(test_h.text.values)
    res.setdefault("own_1pct_threshold", {})[name] = t_own
    for fam in fams:
        a = ai[ai.family == fam]
        if name == "stylometric_lr": a = a[a.split != "train"]   # trained on our pairs: score only unseen twins
        if not len(a): continue
        res.setdefault(name, {})[fam] = dict(at_0_5=metrics(h, f(a.text.values), a["mode"].values, .5),
                                             at_own_1pct=metrics(h, f(a.text.values), a["mode"].values, t_own))
    print(name, {k: round(v["at_0_5"]["auroc"], 3) for k, v in res[name].items()}, flush=True)
json.dump(res, open("results/a/a14_detector_eval.json", "w"), indent=2, default=float)

# ---------- leave-one-family-out ----------
for fam in [f for f in LOFO_FAMS if f in fams]:
    tr = length_match(data[(data.split == "train") & (data.family != fam)])
    mm, tt = train_roberta(tr)
    hc = score(mm, tt, calib[calib.y == 0].text.values); t_own = float(np.quantile(hc, .99))
    a = ai[ai.family == fam]
    r = metrics(score(mm, tt, test_h.text.values), score(mm, tt, a.text.values), a["mode"].values, t_own)
    r["n_train"] = len(tr); res.setdefault("A_leave_one_family_out", {})[fam] = r
    print("LOFO", fam, json.dumps(r, default=float), flush=True)
    del mm; torch.mps.empty_cache() if dev == "mps" else None
    json.dump(res, open("results/a/a14_detector_eval.json", "w"), indent=2, default=float)
lofo = res.get("A_leave_one_family_out", {})
if lofo:
    res["A_unseen_family_tpr_mean"] = float(np.mean([v["tpr_at_threshold"] for v in lofo.values()]))
json.dump(res, open("results/a/a14_detector_eval.json", "w"), indent=2, default=float)

# flat table for the paper
rows = []
for fam in fams:
    if fam in lofo: rows.append(dict(detector="A (ours), family held out", family=fam, **{k: lofo[fam][k] for k in ["n_ai", "auroc", "tpr_at_1pct_fpr_test", "tpr_at_threshold", "recall_scratch_at_threshold", "recall_rewrite_at_threshold", "recall_notes_at_threshold"]}))
    for name in others:
        if fam not in res[name]: continue
        r = res[name][fam]["at_own_1pct"]
        rows.append(dict(detector=name, family=fam, **{k: r[k] for k in ["n_ai", "auroc", "tpr_at_1pct_fpr_test", "tpr_at_threshold", "recall_scratch_at_threshold", "recall_rewrite_at_threshold", "recall_notes_at_threshold"]}, tpr_at_0_5=res[name][fam]["at_0_5"]["tpr_at_0_5"]))
pd.DataFrame(rows).round(3).to_csv("results/a/a14_by_family.csv", index=False)
print("A14_DONE", flush=True)
