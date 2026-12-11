"""Build the blind hand-labelling materials, 200-review version (replaces the 240 set of a07).

Three blocks, all 30-250 words (the cap keeps long 2026 reviews from standing out):
  pre   100  shared sample, 1 Jan 2021 - 29 Nov 2022
  post   50  shared sample, 30 Nov 2022 - Sep 2023
  2026   50  hand-saved amazon.com snapshot (a09/a10), reviews dated after Sep 2023
Within each block: half flagged by at least one detector (score >= 0.5 on ours = A,
Fakespot or HC3), half flagged by none. The flagged half is spread as evenly as the
supply allows over four flag groups: A only, Fakespot only, HC3 only, 2+ detectors.
No known-answer anchors. Date clues (calendar dates, years, year-numbered model names)
are replaced by [date] in every text. Reviews that talk about AI/bot/ChatGPT reviews are
left out of the draw (they give away the period and invite the label).
Old 240-item files are kept in labelling/old_240/. Outputs go to labelling/.
"""
import os, re, shutil, random
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

SEED = 2026; random.seed(SEED)
R = "."
OUT = "data/a/labelling"

# ---- keep the old 240 set ----
os.makedirs(f"{OUT}/old_240", exist_ok=True)
for fn in ["labelling_sheet_LAMA.xlsx", "labelling_sheet_THAMER.xlsx", "labelling_merge_template.xlsx",
           "ANSWER_KEY_do_not_open_until_both_done.xlsx"]:
    if os.path.exists(f"{OUT}/{fn}") and not os.path.exists(f"{OUT}/old_240/{fn}"):
        shutil.move(f"{OUT}/{fn}", f"{OUT}/old_240/{fn}")

# ---- shared sample with scores ----
s = pd.read_parquet(f"{R}/data/sample.parquet")
s = s.merge(pd.read_parquet(f"{R}/results/scores/b_scores_fakespot.parquet").rename(columns={"ai_score": "fakespot"}), on="review_id")
s = s.merge(pd.read_parquet(f"{R}/results/scores/b_scores_hc3.parquet").rename(columns={"ai_score": "hc3"}), on="review_id")
s = s.merge(pd.read_parquet("results/a/a06_scores_A_shared_sample.parquet").rename(columns={"p_A": "A"}), on="review_id")
s = s.assign(source="shared_sample", period=np.where(s.post_chatgpt, "post", "pre"),
             block=np.where(s.post_chatgpt, "post_2022_23", "pre_2021_22"),
             review_date=s.date.dt.strftime("%Y-%m-%d"), product="", review_id=s.review_id.astype(str))

# ---- 2026 snapshot with scores ----
z = pd.read_excel("results/a/a10_snapshot_scores.xlsx")
z = z[pd.to_datetime(z.review_date) > "2023-09-30"]
z = pd.DataFrame({"review_id": z.review_id.astype(str), "text": z.review_text.astype(str), "rating": z.star_rating,
                  "helpful_vote": z.helpful_votes, "verified_purchase": z.verified_purchase,
                  "review_date": pd.to_datetime(z.review_date).dt.strftime("%Y-%m-%d"), "month": z.review_date.astype(str).str[:7],
                  "product": z.product_name, "A": z.p_A, "fakespot": z.p_fakespot, "hc3": z.p_hc3,
                  "source": "2026_snapshot", "period": "post", "block": "snapshot_2026"})
z = z.drop_duplicates("text")

cols = ["review_id", "text", "rating", "helpful_vote", "verified_purchase", "review_date", "month", "product",
        "A", "fakespot", "hc3", "source", "period", "block"]
d = pd.concat([s[cols], z[cols]], ignore_index=True)
nw = d.text.str.split().str.len()
d = d[(nw >= 30) & (nw <= 250)]  # cap: 2026 reviews run long, which would give the period away
AI_TALK = re.compile(r"\b(ai|a\.i\.|chat ?gpt|chatbot|bots?|artificial intelligence|generated)\b", re.I)
d = d[~d.text.str.contains(AI_TALK.pattern, flags=re.I)]

fa, ff, fh = d.A >= .5, d.fakespot >= .5, d.hc3 >= .5
nflag = fa.astype(int) + ff + fh
d["flagged"] = nflag > 0
d["flag_group"] = np.select([nflag >= 2, fa, ff, fh], ["2+ detectors", "A only", "Fakespot only", "HC3 only"], "none")
d["flagged_by"] = ["+".join(n for n, f in zip(["A", "Fakespot", "HC3"], x) if f) or "none"
                   for x in zip(fa, ff, fh)]

GROUPS = ["A only", "Fakespot only", "HC3 only", "2+ detectors"]
def take_flagged(g, n):
    """n flagged reviews spread evenly over GROUPS; a group short on supply hands its quota on."""
    avail = {k: (g.flag_group == k).sum() for k in GROUPS}
    quota = {k: 0 for k in GROUPS}
    order = GROUPS[:]
    while sum(quota.values()) < n:
        open_ = [k for k in order if quota[k] < avail[k]]
        assert open_, "not enough flagged reviews"
        for k in open_:
            if sum(quota.values()) < n: quota[k] += 1
    return pd.concat([g[g.flag_group == k].sample(n=q, random_state=SEED) for k, q in quota.items() if q])

parts = []
for blk, n in [("pre_2021_22", 100), ("post_2022_23", 50), ("snapshot_2026", 50)]:
    g = d[d.block == blk]
    parts += [take_flagged(g[g.flagged], n // 2), g[~g.flagged].sample(n=n // 2, random_state=SEED)]
allr = pd.concat(parts, ignore_index=True)

# ---- mask date clues ----
MON = r"(jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sept?(ember)?|oct(ober)?|nov(ember)?|dec(ember)?)\.?"
YEAR = r"(19[89]\d|20[0-3]\d)"
DATE_RULES = [
    re.compile(rf"\b{MON}\s+\d{{1,2}}(st|nd|rd|th)?,?\s+{YEAR}\b", re.I),        # June 03, 2026
    re.compile(rf"\b\d{{1,2}}(st|nd|rd|th)?\s+(of\s+)?{MON}\s*,?\s+{YEAR}\b", re.I),  # 3 June 2026
    re.compile(rf"\b{MON}\s*,?\s+(of\s+)?{YEAR}\b", re.I),                          # Nov 2025
    re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-](\d{4}|\d{2})\b"),                       # 7/25/2017, 7/25/17
    re.compile(rf"\b{YEAR}s?\b"),                                                   # 2024, 2020s
    re.compile(r"(?<!\w)['’](1\d|2\d)\b"),                                          # '24
    re.compile(r"\b(iphone|galaxy|pixel|ipad|macbook|apple watch|series)\s*(s|x|se)?\s?\d{1,2}\s?(pro|max|plus|ultra|mini|\+)*\b", re.I),
]
def mask(t):
    for r in DATE_RULES: t = r.sub("[date]", t)
    return t
allr["original_text"] = allr.text
allr["text"] = allr.text.map(mask)
allr["date_masked"] = allr.text != allr.original_text

allr = allr.sample(frac=1, random_state=SEED).reset_index(drop=True)
allr.insert(0, "item_id", [f"R{i:03d}" for i in range(1, len(allr) + 1)])
assert len(allr) == 200 and allr.text.is_unique and allr.review_id.is_unique

# ---- sheets (same layout as a07) ----
HDR = PatternFill("solid", fgColor="1F3A5F"); WH = Font(bold=True, color="FFFFFF")
N = len(allr)

def instructions(ws, who):
    lines = [f"Blind hand-labelling sheet: {who}", "",
             f"Task: for each of the {N} reviews, decide whether the text was written by a person or by an AI tool (such as ChatGPT), including a person's review that AI rewrote or polished.",
             "Labels (pick from the dropdown in column C):",
             "   human   = you are fairly confident a person wrote it",
             "   unsure  = you cannot tell; use this honestly rather than guessing",
             "   AI      = you are fairly confident AI wrote or substantially rewrote it",
             "Reason (column D): one short line, e.g. 'generic praise, no personal detail', 'typos and slang', 'reads like marketing copy'.",
             "", "Rules:",
             "1. Label alone. Do not discuss reviews or show your sheet to your partner until both of you have finished.",
             "2. Do not look up the review, the product or any detector score. Judge the text only.",
             "3. Do not open the answer key file.",
             "4. The order is random; treat every review the same.",
             "5. Dates, years and year-numbered model names have been replaced by [date] in every review. Do not try to guess them; judge the writing.",
             "6. Work in sittings of about 50 reviews and take breaks; expect roughly 3 to 3.5 hours in total.",
             "7. Do not edit columns A and B. The star rating is hidden on purpose.", "",
             "When both are done, send the file to Lama; the two sheets are merged into labelling_merge_template.xlsx by item_id."]
    for i, t in enumerate(lines, 1):
        ws.cell(i, 1, t).alignment = Alignment(wrap_text=True, vertical="top")
    ws["A1"].font = Font(bold=True, size=14); ws.column_dimensions["A"].width = 120

def blind(path, who):
    wb = Workbook(); ins = wb.active; ins.title = "Instructions"; instructions(ins, who)
    ws = wb.create_sheet("Label")
    for j, c in enumerate(["item_id", "review text", "label", "reason"], 1):
        x = ws.cell(1, j, c); x.fill = HDR; x.font = WH
    for i, r in enumerate(allr.itertuples(), 2):
        ws.cell(i, 1, r.item_id); ws.cell(i, 2, r.text).alignment = Alignment(wrap_text=True, vertical="top")
        for j in (1, 3, 4): ws.cell(i, j).alignment = Alignment(vertical="top", wrap_text=(j == 4))
    dv = DataValidation(type="list", formula1='"human,unsure,AI"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Label", error="Choose human, unsure or AI")
    ws.add_data_validation(dv); dv.add(f"C2:C{N+1}")
    for c, w in zip("ABCD", [9, 95, 11, 45]): ws.column_dimensions[c].width = w
    ws.freeze_panes = "A2"; wb.active = 1; wb.save(path)

blind(f"{OUT}/labelling_sheet_LAMA.xlsx", "Lama")
blind(f"{OUT}/labelling_sheet_THAMER.xlsx", "Thamer")

key = allr.rename(columns={"block": "block", "A": "score_A_ours", "fakespot": "score_fakespot", "hc3": "score_hc3",
                           "text": "text_shown", "product": "product_2026"})
key["group"] = np.where(key.flagged, "flagged", "unflagged")
key = key[["item_id", "review_id", "period", "source", "block", "group", "flag_group", "flagged_by",
           "score_A_ours", "score_fakespot", "score_hc3", "review_date", "month", "rating", "helpful_vote",
           "verified_purchase", "product_2026", "date_masked", "text_shown", "original_text"]]
with pd.ExcelWriter(f"{OUT}/ANSWER_KEY_do_not_open_until_both_done.xlsx") as w:
    pd.DataFrame({"note": [
        "Do not open until both labellers have finished.",
        "period: pre = before 30 Nov 2022, post = on or after. source: shared_sample (Amazon Reviews 2023, Beauty) or 2026_snapshot (hand-saved amazon.com pages).",
        "block: pre_2021_22 (100), post_2022_23 (50), snapshot_2026 (50). Each block is half flagged, half unflagged.",
        "group: flagged = at least one detector scores >= 0.5; flag_group spreads the flagged half over A only / Fakespot only / HC3 only / 2+ detectors.",
        "Scores: score_A_ours = Lama's pilot detector; score_fakespot, score_hc3 as in Thamer's scoring (a10 for the snapshot).",
        "text_shown has dates, years and year-numbered model names replaced by [date]; original_text is unchanged.",
        "Excluded from the draw: reviews under 30 or over 250 words, reviews that mention AI/bots/ChatGPT, snapshot reviews dated on or before Sep 2023.",
        f"Sampling: seed {SEED}, script a11_build_labelling_200.py. The earlier 240-item set is in labelling/old_240/."]}
    ).to_excel(w, sheet_name="README", index=False)
    key.to_excel(w, sheet_name="key", index=False)

wb = Workbook(); ws = wb.active; ws.title = "Merged"
hdr = ["item_id", "review text", "Lama label", "Lama reason", "Thamer label", "Thamer reason", "agree?", "final agreed label", "how the disagreement was resolved"]
for j, c in enumerate(hdr, 1):
    x = ws.cell(1, j, c); x.fill = HDR; x.font = WH
for i, r in enumerate(allr.itertuples(), 2):
    ws.cell(i, 1, r.item_id); ws.cell(i, 2, r.text).alignment = Alignment(wrap_text=True, vertical="top")
    ws.cell(i, 7, f'=IF(OR(C{i}="",E{i}=""),"",IF(C{i}=E{i},"yes","no"))')
dv = DataValidation(type="list", formula1='"human,unsure,AI"', allow_blank=True)
ws.add_data_validation(dv); dv.add(f"H2:H{N+1}")
for c, w_ in zip("ABCDEFGHI", [9, 80, 11, 30, 11, 30, 8, 14, 40]): ws.column_dimensions[c].width = w_
ws.freeze_panes = "A2"
n = N + 1
sm = wb.create_sheet("Summary")
for i, (k, v) in enumerate([("Items labelled by both", f'=COUNTIFS(Merged!C2:C{n},"<>",Merged!E2:E{n},"<>")'),
                            ("Raw agreement", f'=IFERROR(COUNTIF(Merged!G2:G{n},"yes")/B1,"")'),
                            ("Note", "Cohen's kappa and per-block / per-group results are computed in Python against the answer key after merging.")], 1):
    sm.cell(i, 1, k).font = Font(bold=True); sm.cell(i, 2, v)
sm.column_dimensions["A"].width = 26; sm.column_dimensions["B"].width = 90
wb.save(f"{OUT}/labelling_merge_template.xlsx")

print(pd.crosstab(key.block, key.flag_group, margins=True))
print("supply per block/group:\n", pd.crosstab(d.block, d.flag_group))
print("texts with [date]:", int(key.date_masked.sum()), key.groupby("block").date_masked.sum().to_dict())
print(key.original_text.str.split().str.len().groupby(key.block).describe().round(0))
