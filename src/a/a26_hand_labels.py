"""Hand-label analysis (run only after both labellers finished; opens the answer key).
1) Merge Lama's and Thamer's sheets -> labelling/labelling_merged.xlsx (Merged, Disagreements, Summary sheets; contains texts, NOT committed)
2) Agreement: raw, Cohen's kappa (3-class; AI vs not-AI with unsure->not AI; on items neither marked unsure), by block and flagged group
3) With the answer key: human AI-label share by block (reweighted to the population: the draw over-sampled detector-flagged
   reviews, 50/50 within each block, spread evenly over four flag groups), detector agreement with the human labels,
   style features vs human AI-labels, and the most common reasons. Stratified bootstrap (1,000) for 95% CIs.
4) Final labels: agreed items keep their label; the 97 disagreements were split between the labellers, each settling
   their items alone after reading both labels and reasons (still blind to block and scores). Inputs (contain texts, NOT
   committed): labelling/disagreements_for_sunday.xlsx (Lama), labelling/labelling_disagreements_97_THAMER.xlsx (Thamer);
   R014/R017, left open by both, set to human by Lama on 13 Dec. Adds final-label shares, detector AUROC and flag rates
   against the final label, and results/a26_resolution_switches.csv (kept own label / took the other's).
Outputs: results/a26_*.csv / .json, results/a26_labels_ids_only.csv (ids + labels + reasons, no text)
"""
import json, re, string, numpy as np, pandas as pd, openpyxl
from collections import Counter
from sklearn.metrics import cohen_kappa_score, roc_auc_score

L = pd.read_excel("data/a/labelling/labelling_sheet_LAMA.xlsx", "Label").dropna(subset=["item_id"])
T = pd.read_excel("data/a/labelling/labelling_sheet_THAMER.xlsx", "Label").dropna(subset=["item_id"])
K = pd.read_excel("data/a/labelling/ANSWER_KEY_do_not_open_until_both_done.xlsx", "key", dtype={"review_id": str})
norm = lambda x: {"ai": "AI", "human": "human", "unsure": "unsure"}.get(str(x).strip().lower(), np.nan)
L["label"] = L.label.map(norm); T["label"] = T.label.map(norm)
m = (K.merge(L[["item_id", "label", "reason"]].rename(columns={"label": "lama", "reason": "lama_reason"}), on="item_id")
      .merge(T[["item_id", "label", "reason"]].rename(columns={"label": "thamer", "reason": "thamer_reason"}), on="item_id"))
assert len(m) == 200 and m.lama.notna().all() and m.thamer.notna().all(), (len(m), m.lama.isna().sum(), m.thamer.isna().sum())
m["agree"] = m.lama == m.thamer

# ---------- final labels: agreed items keep the shared label; the 97 disagreements were split between the two labellers,
# each deciding alone after reading both labels and reasons (blind to block and scores); 4 items were settled by both (all agree)
RL = pd.read_excel("data/a/labelling/disagreements_for_sunday.xlsx", "Disagreements").rename(columns={"Item": "item_id", "FINAL label": "final", "How resolved / note": "why"})
RT = pd.read_excel("data/a/labelling/labelling_disagreements_97_THAMER.xlsx", "Disagreements").rename(columns={"Item": "item_id", "Final label": "final", "Final reason": "why"})
RL = RL[RL.final.notna()].assign(resolver="lama")[["item_id", "final", "why", "resolver"]]
RT = RT[RT.final.notna()].assign(resolver="thamer")[["item_id", "final", "why", "resolver"]]
RX = pd.DataFrame({"item_id": ["R014", "R017"], "final": ["human", "human"], "why": ["settled by Lama after review (13 Dec)"] * 2, "resolver": ["lama"] * 2})
R = pd.concat([RL, RT, RX]); R["final"] = R.final.map(norm)
both = R[R.item_id.duplicated(keep=False)]
assert both.groupby("item_id").final.nunique().eq(1).all(), both
R = R.groupby("item_id").agg(final=("final", "first"), why=("why", lambda x: " | ".join(map(str, x))),
                             resolver=("resolver", lambda x: "both" if len(x) > 1 else x.iloc[0])).reset_index()
m = m.merge(R, on="item_id", how="left")
m.loc[m.agree, "final"] = m.lama[m.agree]; m.loc[m.agree, "resolver"] = "agreed"
assert m.final.notna().all() and set(m.item_id[~m.agree]) <= set(R.item_id), m.final.isna().sum()
own = lambda r: r.lama if r.resolver == "lama" else r.thamer
oth = lambda r: r.thamer if r.resolver == "lama" else r.lama
res_ = m[m.resolver.isin(["lama", "thamer"])].copy()
res_["kept_own"] = [f == own(r) for f, (_, r) in zip(res_.final, res_.iterrows())]
res_["took_other"] = [f == oth(r) for f, (_, r) in zip(res_.final, res_.iterrows())]
sw = res_.groupby("resolver").agg(n=("item_id", "size"), kept_own=("kept_own", "sum"), took_other=("took_other", "sum"))
sw["neither"] = sw.n - sw.kept_own - sw.took_other
sw.loc["both (overlap, all agree)"] = [int((m.resolver == "both").sum()), np.nan, np.nan, np.nan]
sw.to_csv("results/a/a26_resolution_switches.csv")

# ---------- 1) merged workbook ----------
wb = openpyxl.load_workbook("data/a/labelling/labelling_merge_template.xlsx"); ws = wb["Merged"]
pos = {ws.cell(r, 1).value: r for r in range(2, ws.max_row + 1)}
for _, r in m.iterrows():
    i = pos[r.item_id]
    ws.cell(i, 3, r.lama); ws.cell(i, 4, r.lama_reason); ws.cell(i, 5, r.thamer); ws.cell(i, 6, r.thamer_reason)
    ws.cell(i, 8, r.final); ws.cell(i, 9, "agreed" if r.agree else f"resolved by {r.resolver}: {r.why}")
d = wb.create_sheet("Disagreements")
d.append(["item_id", "review text (as shown)", "Lama label", "Lama reason", "Thamer label", "Thamer reason", "final agreed label", "how resolved"])
for _, r in m[~m.agree].iterrows():
    d.append([r.item_id, r.text_shown, r.lama, r.lama_reason, r.thamer, r.thamer_reason, r.final, f"{r.resolver}: {r.why}"])
d.column_dimensions["B"].width = 90
for row in d.iter_rows(min_row=2):
    row[1].alignment = openpyxl.styles.Alignment(wrap_text=True, vertical="top")
wb.save("data/a/labelling/labelling_merged.xlsx")

# ---------- population weights (replicates the a11 draw frame) ----------
s = pd.read_parquet("data/sample.parquet")
for n, f in [("fakespot", "b_scores_fakespot"), ("hc3", "b_scores_hc3")]:
    s = s.merge(pd.read_parquet(f"results/scores/{f}.parquet").rename(columns={"ai_score": n}), on="review_id")
s = s.merge(pd.read_parquet("results/a/a06_scores_A_shared_sample.parquet").rename(columns={"p_A": "A"}), on="review_id")
s["block"] = np.where(s.post_chatgpt, "post_2022_23", "pre_2021_22")
z = pd.read_excel("results/a/a10_snapshot_scores.xlsx"); z = z[pd.to_datetime(z.review_date) > "2023-09-30"]
z = pd.DataFrame({"text": z.review_text.astype(str), "A": z.p_A, "fakespot": z.p_fakespot, "hc3": z.p_hc3, "block": "snapshot_2026"}).drop_duplicates("text")
fr = pd.concat([s[["text", "A", "fakespot", "hc3", "block"]], z], ignore_index=True)
nw = fr.text.str.split().str.len(); fr = fr[(nw >= 30) & (nw <= 250)]
fr = fr[~fr.text.str.contains(r"\b(ai|a\.i\.|chat ?gpt|chatbot|bots?|artificial intelligence|generated)\b", case=False)]
fa, ff, fh = fr.A >= .5, fr.fakespot >= .5, fr.hc3 >= .5; nf = fa.astype(int) + ff + fh
fr["flag_group"] = np.select([nf >= 2, fa, ff, fh], ["2+ detectors", "A only", "Fakespot only", "HC3 only"], "none")
pop = fr.groupby(["block", "flag_group"]).size().rename("N").reset_index()
pop["pop_share"] = pop.N / pop.groupby("block").N.transform("sum")
smp = m.groupby(["block", "flag_group"]).size().rename("n").reset_index()
pop = pop.merge(smp, on=["block", "flag_group"], how="left")
pop.to_csv("results/a/a26_strata_weights.csv", index=False)
m = m.merge(pop[["block", "flag_group", "pop_share", "n"]], on=["block", "flag_group"])
m["w"] = m.pop_share / m.n          # weights sum to 1 within each block

# ---------- 2) agreement ----------
def kap(a, b):
    a, b = list(a), list(b)
    return cohen_kappa_score(a, b) if len(set(a) | set(b)) > 1 else np.nan
def agree_stats(g):
    a, b = g.lama, g.thamer; nu = (a != "unsure") & (b != "unsure")
    return pd.Series({"n": len(g), "raw_agreement": (a == b).mean(), "kappa_3class": kap(a, b),
                      "kappa_AI_vs_not": kap(a == "AI", b == "AI"),
                      "n_no_unsure": int(nu.sum()), "kappa_no_unsure": kap(a[nu], b[nu]),
                      "lama_AI": (a == "AI").sum(), "thamer_AI": (b == "AI").sum(),
                      "lama_unsure": (a == "unsure").sum(), "thamer_unsure": (b == "unsure").sum()})
ag = pd.concat([agree_stats(m).rename("all"),
                *[agree_stats(g).rename(k) for k, g in m.groupby("block")],
                *[agree_stats(g).rename(k) for k, g in m.groupby("group")],
                *[agree_stats(g).rename(f"{b} / {k}") for (b, k), g in m.groupby(["block", "group"])]], axis=1).T
ag.to_csv("results/a/a26_agreement.csv")
ct = pd.crosstab(m.lama, m.thamer); ct.to_csv("results/a/a26_confusion_lama_x_thamer.csv")

# ---------- 3) answer-key analysis ----------
sc = {"AI": 1.0, "unsure": 0.5, "human": 0.0}
m["h_lama"] = m.lama.map(sc); m["h_thamer"] = m.thamer.map(sc); m["h_mean"] = (m.h_lama + m.h_thamer) / 2
m["both_AI"] = (m.lama == "AI") & (m.thamer == "AI"); m["either_AI"] = (m.lama == "AI") | (m.thamer == "AI")
m["consensus"] = np.where(m.agree & (m.lama != "unsure"), m.lama, None)

# detector scores
a15 = pd.read_parquet("results/a/a15_scores_shared.parquet")[["review_id", "p_A_cal"]].assign(review_id=lambda x: x.review_id.astype(str))
snap = pd.read_excel("results/a/a15_scores_snapshot.xlsx")[["review_id", "p_A_final_cal"]].rename(columns={"p_A_final_cal": "p_A_cal"}).assign(review_id=lambda x: x.review_id.astype(str))
ours = pd.concat([a15, snap]).drop_duplicates("review_id")
m = m.merge(ours, on="review_id", how="left").merge(pd.read_parquet("results/a/a25_labelled_scores.parquet").drop(columns="review_id"), on="item_id")
assert m.p_A_cal.notna().all(), m.p_A_cal.isna().sum()
ex = json.load(open("results/a/a23_extra_summary.json")); fdg_thr = json.load(open("results/a/a17_fastdetectgpt.json"))["threshold_1pct_fpr_calib"]
DET = {"ours": ("p_A_cal", 0.1666666716337204), "fakespot": ("score_fakespot", 0.8853305578231812),
       "hc3": ("score_hc3", 0.9944871068000793), "desklib": ("p_desklib", ex["desklib"]["threshold_1pct"]),
       "binoculars": ("bino_ai", ex["binoculars"]["threshold_1pct"]), "fast_detectgpt": ("fdg", fdg_thr)}
DEF = {"fakespot": 0.5, "hc3": 0.5, "desklib": 0.5, "binoculars": -0.8536}
for k, (c, t) in DET.items():
    m[c] = m[c].astype(float); m[f"flag_{k}"] = m[c] >= t
    if k in DEF: m[f"flagdef_{k}"] = m[c] >= DEF[k]

def wmean(x, w): return np.sum(x * w) / np.sum(w)
def wcorr(x, y, w):
    mx, my = wmean(x, w), wmean(y, w); return np.sum(w * (x - mx) * (y - my)) / np.sqrt(np.sum(w * (x - mx) ** 2) * np.sum(w * (y - my) ** 2))
def wrank(x): return pd.Series(x).rank().to_numpy()
def wauc(y, s, w):
    y = np.asarray(y, bool); s = np.asarray(s); w = np.asarray(w)
    if y.all() or (~y).all(): return np.nan
    sp, wp, sn, wn = s[y], w[y], s[~y], w[~y]
    gt = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
    return np.sum(wp[:, None] * wn[None, :] * gt) / (wp.sum() * wn.sum())

def stats(g):
    w = g.w.to_numpy(); o = {}
    for who in ["lama", "thamer"]:
        o[f"AI_share_{who}"] = wmean((g[who] == "AI").to_numpy(), w)
        o[f"unsure_share_{who}"] = wmean((g[who] == "unsure").to_numpy(), w)
    o["AI_share_both"] = wmean(g.both_AI.to_numpy(), w); o["AI_share_either"] = wmean(g.either_AI.to_numpy(), w)
    o["AI_share_final"] = wmean((g.final == "AI").to_numpy(), w); o["unsure_share_final"] = wmean((g.final == "unsure").to_numpy(), w)
    o["human_share_final"] = wmean((g.final == "human").to_numpy(), w)
    o["mean_human_score"] = wmean(g.h_mean.to_numpy(), w)
    hm = g.h_mean.to_numpy(); cons = g.consensus.to_numpy()
    for k, (c, t) in DET.items():
        x = g[c].to_numpy(); f = g[f"flag_{k}"].to_numpy()
        o[f"{k}_flag_rate"] = wmean(f, w)
        o[f"{k}_spearman_vs_human"] = wcorr(wrank(x), wrank(hm), w) if hm.std() > 0 else np.nan
        o[f"{k}_auroc_vs_either_AI"] = wauc(g.either_AI, x, w)
        fa = (g.final == "AI").to_numpy(); fh = (g.final == "human").to_numpy(); fm = fa | fh
        o[f"{k}_auroc_vs_final_AI"] = wauc(fa[fm], x[fm], w[fm]) if fm.sum() > 1 else np.nan
        o[f"{k}_flag_rate_on_final_AI"] = wmean(f[fa], w[fa]) if fa.any() else np.nan
        o[f"{k}_flag_rate_on_final_human"] = wmean(f[fh], w[fh]) if fh.any() else np.nan
        cm = cons != None
        if cm.sum() > 1:
            yy = cons[cm] == "AI"; ww = w[cm]
            o[f"{k}_accuracy_consensus"] = wmean((f[cm] == yy), ww)
            o[f"{k}_flag_rate_on_consensus_AI"] = wmean(f[cm][yy], ww[yy]) if yy.any() else np.nan
            o[f"{k}_flag_rate_on_consensus_human"] = wmean(f[cm][~yy], ww[~yy]) if (~yy).any() else np.nan
        for who in ["lama", "thamer"]:
            a = (g[who] == "AI").to_numpy()
            o[f"{k}_kappa_vs_{who}"] = kap(f, a)
    return pd.Series(o)

rng = np.random.default_rng(2026)
def boot(g, B=1000):
    st = [g.groupby(["block", "flag_group"]).indices[k] for k in g.groupby(["block", "flag_group"]).indices]
    res = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(i, len(i), replace=True) for i in st])
        res.append(stats(g.iloc[idx]))
    return pd.DataFrame(res)
rows = []
for name, g in [("all blocks (within-block weights)", m)] + list(m.groupby("block")):
    g = g.reset_index(drop=True); est = stats(g); bs = boot(g)
    for k, v in est.items():
        rows.append({"sample": name, "metric": k, "estimate": v, "ci_low": bs[k].quantile(.025), "ci_high": bs[k].quantile(.975)})
res = pd.DataFrame(rows); res.to_csv("results/a/a26_results.csv", index=False)

# unweighted by-group descriptive (flagged vs unflagged, by flag group)
desc = m.groupby(["block", "flag_group"]).agg(n=("item_id", "size"), lama_AI=("lama", lambda x: (x == "AI").mean()),
        thamer_AI=("thamer", lambda x: (x == "AI").mean()), mean_human_score=("h_mean", "mean")).reset_index()
desc.to_csv("results/a/a26_by_flag_group.csv", index=False)

# style features (text as shown to labellers) vs human score
def syll(w):
    w = w.lower(); v = re.findall(r"[aeiouy]+", w); n = len(v) - (1 if w.endswith("e") and len(v) > 1 else 0); return max(1, n)
def feats(t):
    words = re.findall(r"[A-Za-z']+", t); n = max(1, len(words)); low = [w.lower() for w in words]
    sents = [x for x in re.split(r"[.!?]+", t) if x.strip()]; ns = max(1, len(sents)); win = 50
    mattr = np.mean([len(set(low[i:i + win])) / win for i in range(0, max(1, n - win + 1))]) if n >= win else len(set(low)) / n
    return dict(words=len(t.split()), mattr=mattr, sent_len=n / ns, punct=100 * sum(c in string.punctuation for c in t) / n,
                excl=100 * t.count("!") / n, flesch=206.835 - 1.015 * n / ns - 84.6 * sum(syll(w) for w in words) / n,
                first_person=100 * sum(w in ("i", "me", "my", "mine", "i'm", "i've") for w in low) / n,
                newlines=t.count("\n"), commas=100 * t.count(",") / n, rating=None)
F = pd.DataFrame([feats(str(t)) for t in m.text_shown]); F["rating"] = m.rating.to_numpy(); F["log_words"] = np.log(F.words)
sty = []
for c in ["log_words", "mattr", "sent_len", "punct", "commas", "excl", "flesch", "first_person", "newlines", "rating"]:
    x = F[c].to_numpy(float)
    bs = []
    for _ in range(1000):
        idx = np.concatenate([rng.choice(i, len(i)) for i in m.groupby(["block", "flag_group"]).indices.values()])
        bs.append(wcorr(wrank(x[idx]), wrank(m.h_mean.to_numpy()[idx]), m.w.to_numpy()[idx]))
    sty.append({"feature": c, "spearman_vs_human_AI_score": wcorr(wrank(x), wrank(m.h_mean.to_numpy()), m.w.to_numpy()),
                "ci_low": np.nanquantile(bs, .025), "ci_high": np.nanquantile(bs, .975),
                "median_if_either_AI": np.median(x[m.either_AI]), "median_if_both_human": np.median(x[(m.lama == "human") & (m.thamer == "human")])})
pd.DataFrame(sty).to_csv("results/a/a26_style_vs_labels.csv", index=False)

# reasons
def rnorm(r): return re.sub(r"\s+", " ", str(r).strip().lower()) if pd.notna(r) else "(none)"
rr = []
for who in ["lama", "thamer"]:
    for lab in ["AI", "unsure", "human"]:
        c = Counter(rnorm(x) for x in m.loc[m[who] == lab, f"{who}_reason"])
        for reason, n in c.most_common(8): rr.append({"labeller": who, "label": lab, "reason": reason, "n": n})
pd.DataFrame(rr).to_csv("results/a/a26_reasons.csv", index=False)

# ids + labels only (no text) for the repository
m[["item_id", "review_id", "source", "block", "group", "flag_group", "lama", "lama_reason", "thamer", "thamer_reason", "agree", "final", "resolver", "w"]] \
    .to_csv("results/a/labels/hand_labels_ids_only.csv", index=False)
pr = lambda s: print(s, flush=True)
pr(ct); pr(ag[["n", "raw_agreement", "kappa_3class", "kappa_AI_vs_not", "n_no_unsure", "kappa_no_unsure", "lama_AI", "thamer_AI"]].round(3).to_string())
pr(res[res.metric.str.contains("AI_share|mean_human")].round(3).to_string())
pr(res[res.metric.str.contains("spearman|auroc|accuracy|flag_rate_on")].query("sample.str.startswith('all')", engine="python").round(3).to_string())
pr(pd.DataFrame(sty).round(3).to_string()); pr(pd.DataFrame(rr).to_string()); pr(desc.round(2).to_string())
print("A26_DONE")
