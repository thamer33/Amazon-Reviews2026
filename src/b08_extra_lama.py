"""Sub-problem B, step 8: H1a and H3 with Student A's detector next to Fakespot.

Reruns the two analyses that need the extra samples (b04) with A's detector:

  H1a  verified badge, pooled main sample + unverified booster (as b04, M5-M8b)
  H3   same 5,000 reviewers before vs after ChatGPT (as b04: Wilcoxon on
       per-user means and reviewer fixed effects)

HC3 has no scores for the booster and the panel, so these use two detectors:
  fakespot  score = probability, flag at 0.5 (as in b04)
  lama      score = raw probability p_A, flag = flag_A (A's 1%-FPR threshold);
            rows with in_training = True are dropped (A trained on them:
            24 main, 86 booster and 30 panel reviews)

review_id is unique only within a sample, so A's scores are joined to each
sample before the main sample and the booster are pooled.

Needs (b02 run for each dataset with the default detector):
  data/b_analysis.parquet, data/b_analysis_unverified.parquet, data/b_analysis_panel.parquet
  results/a/a15_handoff_for_B.csv, results/a/a28_handoff_unverified.csv,
  results/a/a28_handoff_panel.csv

Writes to results/:
  b08_h1a.csv        every H1a model, every term, both detectors, score and flag
  b08_h3_within.csv  per-user means before vs after, Wilcoxon, both detectors
  b08_h3_fe.csv      reviewer fixed effects, both detectors
  b08_table.md       the main numbers as Markdown tables for the paper

Usage:
    python src/b08_extra_lama.py
"""

import json

import pandas as pd

from config import DATA, RESULTS
from io_utils import load_table
from models import CONTROLS, irr_table, nb_fit, within_reviewer
from b04_extra_analysis import PANEL_OUTCOMES, SENSITIVITY_END, panel_fe

DETECTORS = ("fakespot", "lama")
HANDOFF = {"main": "a15_handoff_for_B.csv", "unverified": "a28_handoff_unverified.csv",
           "panel": "a28_handoff_panel.csv"}


def load_lama(name):
    a = pd.read_csv(RESULTS / "a" / HANDOFF[name])
    in_train = a["in_training"].astype(str).str.lower().isin(["true", "1"])
    a = a[~in_train]
    flag = a["flag_A"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    return pd.DataFrame({"review_id": a["review_id"].astype(int),
                         "ai_score": a["p_A"].astype(float), "ai_flag": flag})


def with_detector(df, name, det):
    """Swap in one detector's score and flag for one sample."""
    if det == "fakespot":
        d = df.copy()
        d["ai_flag"] = (d["ai_score"] >= 0.5).astype(int)
    else:
        d = df.drop(columns=["ai_score", "ai_flag"]).merge(load_lama(name), on="review_id")
    d["ai10"] = d["ai_score"] * 10
    return d


def fit_rows(specs, det, form, x):
    rows, tables = [], []
    for name, (formula, data) in specs.items():
        try:
            res, n = nb_fit(formula, data)
        except Exception as e:  # report and keep going, never drop silently
            print(f"{det} {form} {name}: FAILED ({type(e).__name__}: {e})")
            rows.append({"detector": det, "form": form, "model": name, "term": x,
                         "irr": float("nan"), "low": float("nan"), "high": float("nan"),
                         "p_value": float("nan"), "n": len(data), "note": "failed"})
            continue
        t = irr_table(res, name, n).assign(detector=det, form=form)
        tables.append(t)
        for term in (x, f"{x}:verified"):
            if term in set(t["term"]):
                r = t[t["term"] == term].iloc[0]
                rows.append({"detector": det, "form": form, "model": name, "term": term,
                             "irr": r.irr, "low": r.irr_low, "high": r.irr_high,
                             "p_value": r.p_value, "n": n,
                             "note": f"alpha={res.params['alpha']:.2f} ({res.fit_method})"})
                print(f"{det} {form} {name} {term}: IRR = {r.irr:.3f} "
                      f"[{r.irr_low:.3f}, {r.irr_high:.3f}], p = {r.p_value:.3g}, n = {n:,}")
    return rows, tables


def h1a(main, extra):
    rows, tables, info = [], [], {}
    for det in DETECTORS:
        df = (pd.concat([with_detector(main, "main", det), with_detector(extra, "unverified", det)],
                        ignore_index=True)
              .drop_duplicates(["user_id", "text"], keep="first"))
        unv = df[df["verified"] == 0]
        info[det] = {"pooled_reviews": int(len(df)), "unverified_reviews": int(len(unv)),
                     "unverified_flagged": int(unv["ai_flag"].sum()),
                     "verified_flagged": int(df.loc[df["verified"] == 1, "ai_flag"].sum())}
        print(f"\n== H1a {det}: " + json.dumps(info[det]))
        no_verified = CONTROLS.replace(" + verified", "")
        early = df[df["date"] < SENSITIVITY_END]
        for x, form in (("ai10", "score"), ("ai_flag", "flag")):
            specs = {
                "M5_pooled": (f"helpful_vote ~ {x} * verified + {CONTROLS} + log_age + C(source)", df),
                "M6_pooled_month_fe": (f"helpful_vote ~ {x} * verified + {CONTROLS} + C(month) + C(source)", df),
                "M7_pooled_until_2023_03": (f"helpful_vote ~ {x} * verified + {CONTROLS} + log_age + C(source)", early),
                "M8a_verified_only": (f"helpful_vote ~ {x} + {no_verified} + log_age", df[df["verified"] == 1]),
                "M8b_unverified_only": (f"helpful_vote ~ {x} + {no_verified} + log_age + C(source)", unv),
            }
            r, t = fit_rows(specs, det, form, x)
            rows += r
            tables += t
    return pd.DataFrame(rows), info


def h3(panel):
    within, fe, info = [], [], {}
    for det in DETECTORS:
        df = with_detector(panel, "panel", det)
        df = df[df["user_both_periods"] == 1]
        info[det] = {"panel_reviews": int(len(df)), "panel_users": int(df["user_id"].nunique()),
                     "flagged": int(df["ai_flag"].sum())}
        w = within_reviewer(df, PANEL_OUTCOMES).assign(detector=det)
        f = panel_fe(df).assign(detector=det)
        within.append(w)
        fe.append(f)
        print(f"\n== H3 {det}: " + json.dumps(info[det]))
        print(w.round(4).to_string(index=False))
        print(f.round(4).to_string(index=False))
    return pd.concat(within), pd.concat(fe), info


def fmt_p(p):
    if pd.isna(p):
        return "n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def markdown(h1a_rows, within, fe, info):
    lines = ["# Sub-problem B: H1a and H3 with A's detector (b08)", "",
             "Fakespot: score = probability, flag at 0.5. A (lama): raw score p_A, flag at A's "
             "1%-FPR threshold; reviews A trained on are dropped. HC3 has no booster or panel scores.", "",
             "## H1a, pooled main sample + unverified booster (negative binomial IRR)", "",
             "| Form | Model | Term | Fakespot | A (lama) |", "| --- | --- | --- | --- | --- |"]
    keys = [("M5_pooled", "{x}:verified", "AI x verified"),
            ("M8a_verified_only", "{x}", "AI, verified only"),
            ("M8b_unverified_only", "{x}", "AI, unverified only"),
            ("M6_pooled_month_fe", "{x}:verified", "AI x verified, month FE"),
            ("M7_pooled_until_2023_03", "{x}:verified", "AI x verified, until 2023-03")]
    for form, x in (("score", "ai10"), ("flag", "ai_flag")):
        for model, term, label in keys:
            cells = []
            for det in DETECTORS:
                q = h1a_rows[(h1a_rows.detector == det) & (h1a_rows.form == form)
                             & (h1a_rows.model == model) & (h1a_rows.term == term.format(x=x))]
                if q.empty or pd.isna(q.iloc[0]["irr"]):
                    cells.append("n/a")
                else:
                    r = q.iloc[0]
                    cells.append(f"{r.irr:.3f} ({r.low:.3f} to {r.high:.3f}), {fmt_p(r.p_value)}")
            lines.append(f"| {form} | {model} | {label} | " + " | ".join(cells) + " |")
    lines += ["", "Flagged counts: " + "; ".join(
        f"{det}: {v['unverified_flagged']:,} unverified / {v['verified_flagged']:,} verified flagged "
        f"of {v['pooled_reviews']:,} pooled" for det, v in info["h1a"].items()), "",
        "## H3, same reviewers before vs after ChatGPT", "",
        "| Detector | Outcome | Mean before | Mean after | Wilcoxon | FE effect (95% CI) | FE p |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for det in DETECTORS:
        for y in ("ai_flag", "ai_score"):
            w = within[(within.detector == det) & (within.variable == y)]
            f = fe[(fe.detector == det) & (fe.outcome == y)]
            if w.empty or f.empty:
                continue
            w, f = w.iloc[0], f.iloc[0]
            lines.append(f"| {det} | {y} | {w.mean_before:.4f} | {w.mean_after:.4f} | {fmt_p(w.wilcoxon_p)} | "
                         f"{f.post_chatgpt_effect:+.4f} ({f.low:+.4f} to {f.high:+.4f}) | {fmt_p(f.p_value)} |")
    lines += ["", "Panel: " + "; ".join(
        f"{det}: {v['panel_users']:,} users, {v['panel_reviews']:,} reviews, {v['flagged']:,} flagged"
        for det, v in info["h3"].items())]
    return "\n".join(lines) + "\n"


def main():
    RESULTS.mkdir(exist_ok=True)
    main_s = load_table(DATA / "b_analysis.parquet")
    extra = load_table(DATA / "b_analysis_unverified.parquet")
    panel = load_table(DATA / "b_analysis_panel.parquet")
    h1a_rows, h1a_info = h1a(main_s, extra)
    within, fe, h3_info = h3(panel)
    info = {"h1a": h1a_info, "h3": h3_info}
    h1a_rows.round(4).to_csv(RESULTS / "b08_h1a.csv", index=False)
    within.round(4).to_csv(RESULTS / "b08_h3_within.csv", index=False)
    fe.round(4).to_csv(RESULTS / "b08_h3_fe.csv", index=False)
    md = markdown(h1a_rows, within, fe, info)
    (RESULTS / "b08_table.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
