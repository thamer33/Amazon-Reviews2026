"""Paper figures for the Sub-problem A results (vector PDF in paper/figures/).
fig_prevalence.pdf: monthly corrected AI share (ours, 95% CI) + Liang mixture + Fakespot; ChatGPT release marked.
fig_lofo.pdf: share of each family's twins caught at a 1% false-positive threshold, by detector (family held out for ours).
Sources: results/a16_monthly_corrected.csv, results/a16_monthly_mixture.csv, results/a14_by_family.csv
"""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.edgecolor": "#666666"})
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"

m = pd.read_csv("results/a/a16_monthly_corrected.csv"); mix = pd.read_csv("results/a/a16_monthly_mixture.csv")
fig, ax = plt.subplots(figsize=(7.16, 2.5))
a = m[m.detector == "A"]; x = pd.to_datetime(a.month)
ax.fill_between(x, a.ci_lo * 100, a.ci_hi * 100, color=BLUE, alpha=.15, lw=0)
ax.plot(x, a.corrected * 100, "-o", ms=3, lw=2, color=BLUE)
f = m[m.detector == "fakespot@1%FPR"]; ax.plot(pd.to_datetime(f.month), f.corrected * 100, "-", lw=1.2, color=ORANGE)
ax.plot(pd.to_datetime(mix.month), mix.alpha * 100, "--", lw=1.4, color=GRAY)
ax.axvline(pd.Timestamp("2022-11-30"), color="#191919", lw=.8)
ax.text(pd.Timestamp("2022-12-08"), 6.3, "ChatGPT release", fontsize=7, color="#191919")
last = x.iloc[-1] + pd.Timedelta(days=12)
ax.text(last, a.corrected.iloc[-1] * 100, "Our detector\n(95% CI band)", va="center", fontsize=6.5, color="#191919")
ax.text(last, f.corrected.iloc[-1] * 100 + .5, "Fakespot", va="center", fontsize=6.5, color="#191919")
ax.text(last, mix.alpha.iloc[-1] * 100 + .3, "Mixture\nestimate", va="center", fontsize=6.5, color="#191919")
ax.set_xlim(x.iloc[0] - pd.Timedelta(days=15), x.iloc[-1] + pd.Timedelta(days=80)); ax.set_ylim(0, 7)
ax.set_ylabel("Estimated AI-written share (%)"); ax.grid(axis="y", color="#e6e6e6", lw=.5); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("paper/figures/fig_prevalence.pdf"); fig.savefig("results/a/a21_prevalence.png", dpi=200)

b = pd.read_csv("results/a/a14_by_family.csv")
import os
if os.path.exists("results/a/a23_extra_by_family.csv"):     # desklib DeBERTa, Binoculars, Fast-DetectGPT (all twins vs test humans)
    e = pd.read_csv("results/a/a23_extra_by_family.csv").rename(columns={"tpr_at_1pct": "tpr_at_1pct_fpr_test"})
    b = pd.concat([b, e[["detector", "family", "tpr_at_1pct_fpr_test"]]])
dets = [("A (ours), family held out", "Ours (family held out)", BLUE), ("fakespot", "Fakespot", ORANGE),
        ("desklib", "DeBERTa (desklib)", "#6a4ce2"), ("stylometric_lr", "Stylometric LR", AQUA),
        ("binoculars", "Binoculars", "#f2a600"), ("fast_detectgpt", "Fast-DetectGPT", "#ee7fac"), ("hc3", "HC3", GRAY)]
dets = [t for t in dets if (b.detector == t[0]).any()]
fams = ["Qwen", "Llama", "GPT", "Claude"]; K = len(dets)
fig, ax = plt.subplots(figsize=(3.5, 2.3)); w = .8 / K
for k, (key, lab, col) in enumerate(dets):
    v = [b[(b.detector == key) & (b.family == fa)].tpr_at_1pct_fpr_test.iloc[0] * 100 for fa in fams]
    ax.bar(np.arange(4) + (k - (K - 1) / 2) * w, v, w * .9, color=col, label=lab, edgecolor="white", lw=.3)
ax.set_xticks(range(4), fams); ax.set_ylabel("Twins caught at 1% FPR (%)"); ax.set_ylim(0, 105)
ax.legend(fontsize=5.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.3))
ax.grid(axis="y", color="#e6e6e6", lw=.5); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("paper/figures/fig_lofo.pdf"); fig.savefig("results/a/a21_lofo.png", dpi=200)
print("A21_DONE")

# training curves (re-plotted from a19's CSV; AUROC panel zoomed, epoch-0 AUROC 0.47 noted in caption)
c = pd.read_csv("results/a/a19_training_curves.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.75))
a1.plot(c.epoch, c.train_loss, "-o", ms=2.5, lw=1.5, color=BLUE, label="Training")
a1.plot(c.epoch, c.val_loss, "-s", ms=2.5, lw=1.5, color=ORANGE, label="Validation")
a1.set_xlabel("Epoch"); a1.set_ylabel("Cross-entropy loss"); a1.legend(frameon=False, fontsize=6)
cc = c[c.epoch > 0]; a2.plot(cc.epoch, cc.val_auroc, "-s", ms=2.5, lw=1.5, color=ORANGE)
a2.set_ylim(.99, 1.0); a2.set_xlabel("Epoch"); a2.set_ylabel("Validation AUROC")
for a_ in (a1, a2): a_.axvline(2, color="#999999", lw=.6, ls=":"); a_.grid(color="#e6e6e6", lw=.5); a_.set_axisbelow(True); a_.set_xticks(range(4))
fig.tight_layout(); fig.savefig("paper/figures/fig_training_curves.pdf"); fig.savefig("results/a/a21_training_curves.png", dpi=200)
print("curves replotted")
