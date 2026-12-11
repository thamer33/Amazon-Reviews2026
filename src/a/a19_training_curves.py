"""Training curves for the final detector configuration (same data, model and settings as a14), for the paper.
Trains RoBERTa-base for 3 epochs and evaluates every quarter epoch on the validation split:
calibration twins + an equal, rating/length-matched number of calibration humans (never trained on).
Outputs: results/a19_training_curves.csv, paper/figures/fig_training_curves.pdf
"""
import numpy as np, pandas as pd, torch, time, os
from sklearn.metrics import roc_auc_score, log_loss
src = open("src/a/a14_train_final.py").read()
exec(src.split("# ---------- helpers ----------")[0])
exec("def score" + src.split("def score")[1].split("def metrics")[0])
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

E = 3
tr = length_match(data[data.split == "train"]).reset_index(drop=True)
va = length_match(data[data.split == "calib"]).reset_index(drop=True)
print("train", len(tr), "validation", len(va), va.y.value_counts().to_dict(), flush=True)
tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
m = AutoModelForSequenceClassification.from_pretrained("FacebookAI/roberta-base", num_labels=2).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
steps = E * int(np.ceil(len(tr) / (BS * ACC))); sch = get_linear_schedule_with_warmup(opt, int(.06 * steps), steps)
nb = int(np.ceil(len(tr) / BS)); checkpoints = {int(round(nb * q)) for q in (.25, .5, .75, 1.0)}
rows, t0 = [], time.time()
def evaluate(ep_float, run_loss):
    p = np.clip(score(m, tok, va.text.values), 1e-6, 1 - 1e-6)
    rows.append(dict(epoch=ep_float, train_loss=run_loss, val_loss=log_loss(va.y, p), val_auroc=roc_auc_score(va.y, p),
                     val_acc=float(((p >= .5) == va.y).mean())))
    print(rows[-1], f"{time.time() - t0:.0f}s", flush=True); m.train()
p0 = np.clip(score(m, tok, va.text.values), 1e-6, 1 - 1e-6)
rows.append(dict(epoch=0, train_loss=np.nan, val_loss=log_loss(va.y, p0), val_auroc=roc_auc_score(va.y, p0), val_acc=float(((p0 >= .5) == va.y).mean())))
for ep in range(E):
    m.train(); d = tr.sample(frac=1, random_state=ep); win = []
    for bi, i in enumerate(range(0, len(d), BS), 1):
        b = d.iloc[i:i + BS]
        enc = tok(list(b.text), truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
        loss = m(**enc, labels=torch.tensor(b.y.values).to(dev)).loss / ACC
        loss.backward(); win.append(loss.item() * ACC)
        if bi % ACC == 0: opt.step(); sch.step(); opt.zero_grad()
        if bi % 100 == 0 and dev == "mps": torch.mps.empty_cache()
        if bi in checkpoints: evaluate(ep + bi / nb, float(np.mean(win))); win = []
out = pd.DataFrame(rows); out.to_csv("results/a/a19_training_curves.csv", index=False)

plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.7))
a1.plot(out.epoch, out.train_loss, "-o", ms=3, lw=1.5, color="#257de0", label="Training")
a1.plot(out.epoch, out.val_loss, "-s", ms=3, lw=1.5, color="#f47230", label="Validation")
a1.set_xlabel("Epoch"); a1.set_ylabel("Cross-entropy loss"); a1.legend(frameon=False, fontsize=6)
a2.plot(out.epoch, out.val_auroc, "-s", ms=3, lw=1.5, color="#f47230"); a2.set_xlabel("Epoch"); a2.set_ylabel("Validation AUROC")
a1.axvline(2, color="#999999", lw=.6, ls=":"); a2.axvline(2, color="#999999", lw=.6, ls=":")
for a in (a1, a2): a.grid(color="#e6e6e6", lw=.5); a.set_axisbelow(True); a.set_xticks(range(E + 1))
fig.tight_layout(); fig.savefig("paper/figures/fig_training_curves.pdf"); fig.savefig("results/a/a19_training_curves.png", dpi=200)
print("A19_DONE", flush=True)
