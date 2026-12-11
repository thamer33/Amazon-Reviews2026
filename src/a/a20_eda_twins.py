"""Exploratory analysis of the twin training data (human originals vs AI twins), for the paper.
Uses ONLY twin data (data/ai_*.parquet, data/final_pools.parquet twin_train, pilot pools); never labelling/ or the shared sample.
Outputs: results/a20_eda_features.csv, results/a20_logodds.csv, results/a20_drop_reasons.csv, results/a20_rating_mix.csv,
         results/a20_example_candidates.csv, paper/figures/fig_eda_features.pdf, paper/figures/fig_logodds.pdf
"""
import os, re, string
from collections import Counter
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

src = open("src/a/a14_train_final.py").read()
exec(src.split("# ---------- helpers ----------")[0])          # loads ai, data, length_match, ok, clean_ai, ai_files
os.makedirs("paper/figures", exist_ok=True)
LAB = {"qwen7b": "Qwen-7B", "llama8b": "Llama-8B", "gpt": "GPT-5.4-mini", "claude": "Claude Haiku 5.5",
       "qwen": "Qwen-1.5B (pilot)", "smol": "SmolLM2 (pilot)", "phi": "TinyLlama (pilot)"}
ORDER = ["Human", "Qwen-7B", "Llama-8B", "GPT-5.4-mini", "Claude Haiku 5.5", "Qwen-1.5B (pilot)", "SmolLM2 (pilot)", "TinyLlama (pilot)"]

# ---------- drop reasons ----------
dr = []
for tag, f in ai_files.items():
    d = pd.read_parquet(f); d["t"] = d.text.map(clean_ai)
    for t, hw in zip(d.t, d.human_words):
        w = len(t.split())
        if re.search(r"\b(as an ai|i'm sorry|i cannot|language model)\b", t, re.I): r = "refusal / AI talk"
        elif re.search(r"\b(here is|here's (a|an|the)|sure[,!])\b", t, re.I): r = "preamble (here is…)"
        elif re.search(r"\*\*|^#|^\s*[-*•]\s", t, re.M): r = "markdown formatting"
        elif w < 20 or w < 0.5 * hw: r = "too short"
        elif w > 1.5 * hw + 20: r = "too long"
        else: r = "kept"
        dr.append((LAB[tag], r))
drop = pd.crosstab(*zip(*dr)); drop.index.name = "generator"
drop = drop.reindex(ORDER[1:]); drop["total"] = drop.sum(axis=1); drop.to_csv("results/a/a20_drop_reasons.csv"); print(drop.to_string())

# ---------- texts by group ----------
humans = data[(data.y == 0) & (data.split.isin(["train", "calib", "test"]))]
humans = humans[humans.rid.isin(set(ai.rid)) | ~humans.rid.str.startswith("H")]     # twin originals (incl. pilot pools)
grp = [("Human", t) for t in humans.text] + [(LAB[g], t) for g, t in zip(ai.generator, ai.text)]
G = pd.DataFrame(grp, columns=["group", "text"])

def syll(w):
    w = w.lower(); v = re.findall(r"[aeiouy]+", w); n = len(v) - (1 if w.endswith("e") and len(v) > 1 else 0); return max(1, n)
def feats(t):
    words = re.findall(r"[A-Za-z']+", t); n = max(1, len(words)); low = [w.lower() for w in words]
    sents = [s for s in re.split(r"[.!?]+", t) if s.strip()]; ns = max(1, len(sents))
    win = 50
    mattr = np.mean([len(set(low[i:i + win])) / win for i in range(0, max(1, n - win + 1))]) if n >= win else len(set(low)) / n
    return dict(words=len(t.split()), mattr=mattr, sent_len=n / ns,
                punct=100 * sum(c in string.punctuation for c in t) / n, excl=100 * t.count("!") / n,
                flesch=206.835 - 1.015 * n / ns - 84.6 * sum(syll(w) for w in words) / n,
                first_person=100 * sum(w in ("i", "me", "my", "mine", "i'm", "i've") for w in low) / n)
F = pd.concat([G, pd.DataFrame([feats(t) for t in G.text])], axis=1)
summ = F.groupby("group").agg(n=("text", "size"), **{f"{c}_median": (c, "median") for c in ["words", "mattr", "sent_len", "punct", "flesch", "first_person"]}, excl_mean=("excl", "mean"), share_with_excl=("excl", lambda x: (x > 0).mean())).reindex(ORDER)
summ.round(3).to_csv("results/a/a20_eda_features.csv"); print(summ.round(2).to_string())

# ---------- rating mix after matching ----------
tr = length_match(data[data.split == "train"])
rm = (tr.groupby("y").rating.value_counts(normalize=True).unstack() * 100).round(1); rm.index = ["Human", "AI"]
rm.to_csv("results/a/a20_rating_mix.csv"); print(rm)

# ---------- log-odds with informative Dirichlet prior (Monroe et al., 2008) ----------
tok = re.compile(r"[a-z']+")
def grams(t):
    w = tok.findall(t.lower().replace("\u2019", "'")); return w + [a + " " + b for a, b in zip(w, w[1:])]
ca, ch = Counter(), Counter()
for t in ai.text: ca.update(set(grams(t)))      # document frequency, so one long review cannot dominate
for t in humans.text: ch.update(set(grams(t)))
prior = ca + ch; a0 = 1000.0; tot_p = sum(prior.values())
na, nh = sum(ca.values()), sum(ch.values())
rows = []
for w, c in prior.items():
    if c < 25: continue
    aw = a0 * c / tot_p
    d = np.log((ca[w] + aw) / (na + a0 - ca[w] - aw)) - np.log((ch[w] + aw) / (nh + a0 - ch[w] - aw))
    var = 1 / (ca[w] + aw) + 1 / (ch[w] + aw)
    rows.append((w, ca[w] / len(ai) * 100, ch[w] / len(humans) * 100, d / np.sqrt(var)))
lo = pd.DataFrame(rows, columns=["term", "pct_ai_docs", "pct_human_docs", "z"]).sort_values("z")
lo.to_csv("results/a/a20_logodds.csv", index=False)
top_ai, top_h = lo.tail(15).iloc[::-1], lo.head(15)
print("AI:", top_ai.term.tolist()); print("Human:", top_h.term.tolist())

# ---------- figures ----------
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#191919", "ytick.color": "#191919", "pdf.fonttype": 42})
COL = {"Human": "#8c8c8c", "Qwen-7B": "#257de0", "Llama-8B": "#f47230", "GPT-5.4-mini": "#00b894", "Claude Haiku 5.5": "#f2a600",
       "Qwen-1.5B (pilot)": "#ee7fac", "SmolLM2 (pilot)": "#008a17", "TinyLlama (pilot)": "#6a4ce2"}
SHORT = {"Human": "Human", "Qwen-7B": "Qwen-7B", "Llama-8B": "Llama-8B", "GPT-5.4-mini": "GPT", "Claude Haiku 5.5": "Claude",
         "Qwen-1.5B (pilot)": "Qwen-1.5B*", "SmolLM2 (pilot)": "SmolLM2*", "TinyLlama (pilot)": "TinyLl.*"}
panels = [("words", "Words per review", (0, 300)), ("mattr", "Lexical diversity (MATTR)", None), ("sent_len", "Words per sentence", (0, 40)),
          ("punct", "Punctuation per 100 words", (0, 30)), ("first_person", "First-person words per 100 words", (0, 20)), ("flesch", "Flesch reading ease", (0, 110))]
fig, axs = plt.subplots(3, 2, figsize=(7.16, 5.6))
for ax, (c, title, lim) in zip(axs.flat, panels):
    vals = [F.loc[F.group == g, c].values for g in ORDER]
    bp = ax.boxplot(vals, widths=.6, patch_artist=True, showfliers=False, medianprops=dict(color="#191919", lw=1.2), whiskerprops=dict(color="#666666", lw=.7), capprops=dict(color="#666666", lw=.7))
    for p, g in zip(bp["boxes"], ORDER): p.set(facecolor=COL[g], edgecolor="white", lw=.8, alpha=.9)
    ax.set_xticks(range(1, len(ORDER) + 1), [SHORT[g] for g in ORDER], rotation=35, ha="right")
    ax.set_title(title, fontsize=7.5, loc="left"); ax.grid(axis="y", color="#e6e6e6", lw=.5); ax.set_axisbelow(True)
    if lim: ax.set_ylim(*lim)
fig.text(.01, .005, "Boxes: interquartile range and median; whiskers 1.5×IQR; outliers not shown. *pilot models.", fontsize=6.5, color="#666666")
fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig("paper/figures/fig_eda_features.pdf"); fig.savefig("results/a/a20_eda_features.png", dpi=200)

fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.9))
for ax, d, col, title in [(axs[0], top_ai.iloc[::-1], "#257de0", "Over-represented in AI twins"), (axs[1], top_h.iloc[::-1].assign(z=lambda x: -x.z), "#8c8c8c", "Over-represented in human reviews")]:
    ax.barh(range(len(d)), d.z, color=col, height=.7, edgecolor="white", lw=.6)
    ax.set_yticks(range(len(d)), [f"{t}  ({a:.0f}% / {h:.0f}%)" for t, a, h in zip(d.term, d.pct_ai_docs, d.pct_human_docs)], fontsize=6.5)
    ax.set_xlabel("|z| of log-odds ratio (informative prior)"); ax.set_title(title, fontsize=7.5, loc="left"); ax.grid(axis="x", color="#e6e6e6", lw=.5); ax.set_axisbelow(True)
fig.text(.01, .01, "In brackets: share of AI / human reviews containing the term.", fontsize=6.5, color="#666666")
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig("paper/figures/fig_logodds.pdf"); fig.savefig("results/a/a20_logodds.png", dpi=200)

# ---------- example candidates (twin training data only) ----------
pools = pd.read_parquet("data/a/final_pools.parquet").set_index("hid")
cand = ai[ai.generator.isin(["gpt", "claude", "llama8b", "qwen7b"]) & ai.rid.isin(pools.index)].copy()
cand["human"] = pools.loc[cand.rid, "text"].values; cand["title"] = pools.loc[cand.rid, "product_title"].values
cand["hw"] = cand.human.str.split().str.len()
cand = cand[(cand.hw <= 55)].groupby(["generator", "mode"]).head(4)
cand[["generator", "mode", "rating", "title", "human", "text"]].to_csv("results/a/a20_example_candidates.csv", index=False)
print("A20_DONE")
