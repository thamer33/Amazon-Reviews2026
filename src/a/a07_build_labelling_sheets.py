"""Build the blind hand-labelling materials (joint A/B validation).

200 reviews from the shared main sample (30+ words), five strata of 40, each half
pre- and half post-ChatGPT (stratum defined by detector flags at score >= 0.5):
  both_F_H       Fakespot and HC3 both flag
  fakespot_only  Fakespot flags, HC3 does not
  hc3_only       HC3 flags, Fakespot does not
  A_only         A's pilot detector flags, Fakespot and HC3 do not
  none           no detector flags
plus 40 known-answer items: 20 pre-ChatGPT human reviews (A's held-out pool) and
20 AI-generated twins that passed the quality filter. All 240 shuffled, given
neutral item IDs. Outputs go to labelling/.
"""
import re, random
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

SEED = 2026; rng = np.random.default_rng(SEED); random.seed(SEED)
R = "."
s = pd.read_parquet(f"{R}/data/sample.parquet")
s = s.merge(pd.read_parquet(f"{R}/results/scores/b_scores_fakespot.parquet").rename(columns={"ai_score": "fakespot"}), on="review_id")
s = s.merge(pd.read_parquet(f"{R}/results/scores/b_scores_hc3.parquet").rename(columns={"ai_score": "hc3"}), on="review_id")
s = s.merge(pd.read_parquet("results/a/a06_scores_A_shared_sample.parquet").rename(columns={"p_A": "A"}), on="review_id")
f, h, a = s.fakespot >= .5, s.hc3 >= .5, s.A >= .5
s["stratum"] = np.select([f & h, f & ~h, ~f & h, ~f & ~h & a, ~f & ~h & ~a],
                         ["both_F_H", "fakespot_only", "hc3_only", "A_only", "none"], default="")
parts = []
for st in ["both_F_H", "fakespot_only", "hc3_only", "A_only", "none"]:
    for post in [False, True]:
        g = s[(s.stratum == st) & (s.post_chatgpt == post)]
        parts.append(g.sample(n=20, random_state=SEED))
main = pd.concat(parts)
main = main.assign(source="shared_sample", known_label="", period=np.where(main.post_chatgpt, "post", "pre"))

# known-answer items
def clean_ai(t):
    t = re.sub(r"^(\*\*)?(review|title)[:\*]*\s*", "", t.strip(), flags=re.I)
    return t.strip().strip('"').strip()
def ok(t, hw):
    w = len(t.split())
    bad = re.search(r"\b(as an ai|i'm sorry|i cannot|language model|here is|here's (a|an|the))\b|\*\*|#|\[|\]", t, re.I)
    return (not bad) and 0.5 * hw <= w <= 1.5 * hw + 20 and w >= 30
ai = pd.concat([pd.read_parquet(f"data/a/ai_{g}.parquet") for g in ["qwen", "smol", "phi"]])
ai["text"] = ai.text.map(clean_ai); ai = ai[[ok(t, hw) for t, hw in zip(ai.text, ai.human_words)]]
ai = pd.concat([ai[ai.generator == g].sample(n=min((ai.generator == g).sum(), 7), random_state=SEED)
                for g in ["qwen", "smol", "phi"]]).head(20)
known_ai = pd.DataFrame({"review_id": "gen_" + ai.generator + "_" + ai.human_id.astype(str), "text": ai.text.values,
                         "rating": ai.rating.values, "source": "known_ai_generated", "known_label": "AI",
                         "stratum": "known_AI", "period": "n/a", "generator": ai.generator.values, "mode": ai["mode"].values})
ho = pd.read_parquet("data/a/heldout_pool.parquet")
ho = ho[~ho.parent_asin.isin(ai.parent_asin)].sample(n=20, random_state=SEED)  # not the twins' originals' products
known_h = pd.DataFrame({"review_id": "pilot_" + ho.rid.astype(str), "text": ho.text.values, "rating": ho.rating.values,
                        "source": "known_pre_chatgpt_human", "known_label": "human", "stratum": "known_human",
                        "period": "pre", "generator": "", "mode": ""})
keep = ["review_id", "text", "rating", "source", "known_label", "stratum", "period"]
allr = pd.concat([main[keep + ["fakespot", "hc3", "A", "month", "helpful_vote", "verified_purchase"]],
                  known_ai[keep + ["generator", "mode"]], known_h[keep]], ignore_index=True)
allr["review_id"] = allr.review_id.astype(str)
allr = allr.sample(frac=1, random_state=SEED).reset_index(drop=True)
allr.insert(0, "item_id", [f"R{i:03d}" for i in range(1, len(allr) + 1)])
assert len(allr) == 240 and allr.text.is_unique

import os; os.makedirs("data/a/labelling", exist_ok=True)
HDR = PatternFill("solid", fgColor="1F3A5F"); WH = Font(bold=True, color="FFFFFF")

def instructions(ws, who):
    lines = [f"Blind hand-labelling sheet: {who}", "",
             "Task: for each of the 240 reviews, decide whether the text was written by a person or by an AI tool (such as ChatGPT), including a person's review that AI rewrote or polished.",
             "Labels (pick from the dropdown in column C):",
             "   human   = you are fairly confident a person wrote it",
             "   unsure  = you cannot tell; use this honestly rather than guessing",
             "   AI      = you are fairly confident AI wrote or substantially rewrote it",
             "Reason (column D): one short line, e.g. 'generic praise, no personal detail', 'typos and slang', 'reads like marketing copy'.",
             "", "Rules:",
             "1. Label alone. Do not discuss reviews or show your sheet to your partner until both of you have finished.",
             "2. Do not look up the review, the product or any detector score. Judge the text only.",
             "3. Do not open the answer key file.",
             "4. The order is random and some reviews are known answers used to measure labelling accuracy; treat every review the same.",
             "5. Work in sittings of about 60 reviews and take breaks; expect roughly 4 hours in total.",
             "6. Do not edit columns A and B. The star rating is hidden on purpose.", "",
             "When both are done, send the file to Lama; the two sheets are merged into labelling_merge_template.xlsx by item_id."]
    for i, t in enumerate(lines, 1):
        ws.cell(i, 1, t).alignment = Alignment(wrap_text=True, vertical="top")
    ws["A1"].font = Font(bold=True, size=14); ws.column_dimensions["A"].width = 120

def blind(path, who):
    wb = Workbook(); ins = wb.active; ins.title = "Instructions"; instructions(ins, who)
    ws = wb.create_sheet("Label"); cols = ["item_id", "review text", "label", "reason"]  # star rating hidden: it can bias labels toward H2
    for j, c in enumerate(cols, 1):
        x = ws.cell(1, j, c); x.fill = HDR; x.font = WH
    for i, r in enumerate(allr.itertuples(), 2):
        ws.cell(i, 1, r.item_id); ws.cell(i, 2, r.text).alignment = Alignment(wrap_text=True, vertical="top")
        for j in (1, 3, 4): ws.cell(i, j).alignment = Alignment(vertical="top", wrap_text=(j == 4))
    dv = DataValidation(type="list", formula1='"human,unsure,AI"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Label", error="Choose human, unsure or AI")
    ws.add_data_validation(dv); dv.add(f"C2:C{len(allr)+1}")
    for c, w in zip("ABCD", [9, 95, 11, 45]): ws.column_dimensions[c].width = w
    ws.freeze_panes = "A2"; wb.active = 1; wb.save(path)

blind("data/a/labelling/labelling_sheet_LAMA.xlsx", "Lama")
blind("data/a/labelling/labelling_sheet_THAMER.xlsx", "Thamer")

key = allr[["item_id", "review_id", "source", "stratum", "period", "known_label", "fakespot", "hc3", "A",
            "month", "rating", "helpful_vote", "verified_purchase", "generator", "mode", "text"]]
with pd.ExcelWriter("data/a/labelling/ANSWER_KEY_do_not_open_until_both_done.xlsx") as w:
    pd.DataFrame({"note": ["Do not open until both labellers have finished.",
                           "stratum: detector-flag group at score >= 0.5 (shared sample), or known_human / known_AI.",
                           "Scores: fakespot, hc3 = Thamer's; A = Lama's pilot detector. review_id matches the shared sample.",
                           f"Sampling: seed {SEED}, script a07_build_labelling_sheets.py"]}).to_excel(w, sheet_name="README", index=False)
    key.to_excel(w, sheet_name="key", index=False)

wb = Workbook(); ws = wb.active; ws.title = "Merged"
cols = ["item_id", "review text", "Lama label", "Lama reason", "Thamer label", "Thamer reason", "agree?", "final agreed label", "how the disagreement was resolved"]
for j, c in enumerate(cols, 1):
    x = ws.cell(1, j, c); x.fill = HDR; x.font = WH
for i, r in enumerate(allr.itertuples(), 2):
    ws.cell(i, 1, r.item_id); ws.cell(i, 2, r.text).alignment = Alignment(wrap_text=True, vertical="top")
    ws.cell(i, 7, f'=IF(OR(C{i}="",E{i}=""),"",IF(C{i}=E{i},"yes","no"))')
dv = DataValidation(type="list", formula1='"human,unsure,AI"', allow_blank=True)
ws.add_data_validation(dv); dv.add(f"H2:H{len(allr)+1}")
for c, w_ in zip("ABCDEFGHI", [9, 80, 11, 30, 11, 30, 8, 14, 40]): ws.column_dimensions[c].width = w_
ws.freeze_panes = "A2"
n = len(allr) + 1
sm = wb.create_sheet("Summary")
for i, (k, v) in enumerate([("Items labelled by both", f'=COUNTIFS(Merged!C2:C{n},"<>",Merged!E2:E{n},"<>")'),
                            ("Raw agreement", f'=IFERROR(COUNTIF(Merged!G2:G{n},"yes")/B1,"")'),
                            ("Note", "Cohen's kappa and per-stratum accuracy are computed in Python against the answer key after merging.")], 1):
    sm.cell(i, 1, k).font = Font(bold=True); sm.cell(i, 2, v)
sm.column_dimensions["A"].width = 26; sm.column_dimensions["B"].width = 90
wb.save("data/a/labelling/labelling_merge_template.xlsx")
print(allr.stratum.value_counts().to_dict()); print(allr.text.str.split().str.len().describe().round(0).to_dict())
