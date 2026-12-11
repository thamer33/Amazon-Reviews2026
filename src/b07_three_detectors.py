"""Sub-problem B, step 7: rerun the B models with Student A's detector.

Re-estimates H1 (helpful votes), H2 (ratings), the pre-ChatGPT placebo and the
style controls with three detectors side by side on the same 54,448 reviews:

  fakespot  off-the-shelf RoBERTa, score = probability, flag at 0.5
  hc3       off-the-shelf RoBERTa, score = probability, flag at 0.5
  lama      A's twin-trained RoBERTa (results/a/a15_handoff_for_B.csv):
            score = raw probability p_A, flag = flag_A (A's threshold, set at a
            1% false-positive rate on held-out pre-ChatGPT humans)

Why the raw score for A: A's calibrated score (a_score / b_scores_lama ai_score)
is an isotonic step function that is exactly 0 for about 90% of reviews, so a
per-0.1 effect on it is hard to read. The raw score keeps the ranking and is on
the same 0-1 probability scale as Fakespot and HC3. The 24 reviews that A also
used in training (in_training = True) are dropped for A's rows.

Each detector is used two ways: the continuous score (ai10 = score x 10, effect
per +0.1) and the binary flag (flagged vs not flagged).

Needs:
  data/b_analysis.parquet                 from b02 (default fakespot run)
  results/scores/b_scores_hc3.parquet      from b01 --detector hc3
  results/a/a15_handoff_for_B.csv          from Student A (PR #15)

Writes to results/:
  b07_models.csv      every model, every term
  b07_summary.csv     the AI term per model and detector
  b07_diagnostics.csv flagged shares and pre-ChatGPT correlations per detector
  b07_table.md        the main results as Markdown tables for the paper

Usage:
    python src/b07_three_detectors.py
    python src/b07_three_detectors.py --quick   # fewer models, for a first look
"""

import argparse

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from config import DATA, RESULTS
from io_utils import load_table
from models import CONTROLS, irr_table, nb_fit
from b06_style_placebo import RATING_CONTROLS, STYLE, style_features

SENSITIVITY_END = pd.Timestamp("2023-03-31") + pd.Timedelta(days=1)
DETECTORS = ("fakespot", "hc3", "lama")
STYLE_COLS = ["avg_word_len", "avg_sent_len", "punct_rate", "exclaim_rate",
              "first_person", "flesch", "mattr"]


def load_lama(path):
    """A's handoff: review_id, raw score, flag, training overlap."""
    a = pd.read_csv(path)
    a = a[~a["in_training"].astype(bool)]
    flag = a["flag_A"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    return pd.DataFrame({"review_id": a["review_id"].astype(int),
                         "ai_score": a["p_A"].astype(float), "ai_flag": flag})


def with_detector(base, hc3, lama, det):
    """Analysis table with ai_score, ai_flag and ai10 from one detector."""
    d = base.drop(columns=["ai_score", "ai_flag"], errors="ignore")
    if det == "fakespot":
        d = d.merge(base[["review_id", "ai_score"]], on="review_id")
        d["ai_flag"] = (d["ai_score"] >= 0.5).astype(int)
    elif det == "hc3":
        d = d.merge(hc3[["review_id", "ai_score"]], on="review_id")
        d["ai_flag"] = (d["ai_score"] >= 0.5).astype(int)
    else:
        d = d.merge(lama, on="review_id")
    d["ai10"] = d["ai_score"] * 10
    return d


def add_style(base):
    feats = pd.DataFrame([style_features(t) for t in base["text"]], index=base.index)
    base = pd.concat([base, feats], axis=1)
    for c in STYLE_COLS:  # standardised, as in b06
        base[c] = (base[c] - base[c].mean()) / base[c].std()
    return base


def vote_specs(d, x, quick):
    """Negative binomial specs; x is 'ai10' (score) or 'ai_flag' (flag)."""
    pre, post = d[d["post_chatgpt"] == 0], d[d["post_chatgpt"] == 1]
    specs = {
        "H1_base": (f"helpful_vote ~ {x} + {CONTROLS} + log_age", d),
        "H1_placebo_pre_only": (f"helpful_vote ~ {x} + {CONTROLS} + log_age", pre),
        "H1_post_only": (f"helpful_vote ~ {x} + {CONTROLS} + log_age", post),
        "H1_interaction_month_fe": (f"helpful_vote ~ {x} * post_chatgpt + {CONTROLS} + C(month)", d),
    }
    if not quick:
        specs.update({
            "H1_month_fe": (f"helpful_vote ~ {x} + {CONTROLS} + C(month)", d),
            "H1_until_2023_03": (f"helpful_vote ~ {x} + {CONTROLS} + log_age",
                                 d[d["date"] < SENSITIVITY_END]),
            "H1_style_controls": (f"helpful_vote ~ {x} + {CONTROLS} + {STYLE} + log_age", d),
            "H1_style_controls_pre_only": (f"helpful_vote ~ {x} + {CONTROLS} + {STYLE} + log_age", pre),
        })
    return specs


def rating_specs(d, x, quick):
    pre, post = d[d["post_chatgpt"] == 0], d[d["post_chatgpt"] == 1]
    specs = {
        "H2_base": (f"rating ~ {x} + {RATING_CONTROLS} + C(month)", d),
        "H2_placebo_pre_only": (f"rating ~ {x} + {RATING_CONTROLS} + C(month)", pre),
        "H2_post_only": (f"rating ~ {x} + {RATING_CONTROLS} + C(month)", post),
        "H2_interaction": (f"rating ~ {x} * post_chatgpt + {RATING_CONTROLS} + C(month)", d),
    }
    if not quick:
        specs["H2_style_controls"] = (f"rating ~ {x} + {RATING_CONTROLS} + {STYLE} + C(month)", d)
    return specs


def ai_terms(x):
    return (x, f"{x}:post_chatgpt")


def run_detector(d, det, quick, tables, summary):
    for x, form in (("ai10", "score"), ("ai_flag", "flag")):
        if form == "flag" and d["ai_flag"].sum() < 30:
            print(f"{det} flag: too few flagged reviews, skipped")
            continue
        for name, (formula, data) in vote_specs(d, x, quick).items():
            try:
                res, n = nb_fit(formula, data)
            except Exception as e:  # report and keep going, never drop silently
                print(f"{det} {form} {name}: FAILED ({type(e).__name__}: {e})")
                summary.append({"detector": det, "form": form, "model": name,
                                "term": x, "outcome": "helpful_vote (IRR)",
                                "estimate": np.nan, "low": np.nan, "high": np.nan,
                                "p_value": np.nan, "n": len(data), "note": "failed"})
                continue
            t = irr_table(res, name, n).assign(detector=det, form=form)
            tables.append(t)
            for term in ai_terms(x):
                if term in set(t["term"]):
                    r = t[t["term"] == term].iloc[0]
                    summary.append({"detector": det, "form": form, "model": name,
                                    "term": term, "outcome": "helpful_vote (IRR)",
                                    "estimate": r.irr, "low": r.irr_low, "high": r.irr_high,
                                    "p_value": r.p_value, "n": n,
                                    "note": f"alpha={res.params['alpha']:.2f} ({res.fit_method})"})
                    print(f"{det} {form} {name} {term}: IRR = {r.irr:.3f} "
                          f"[{r.irr_low:.3f}, {r.irr_high:.3f}], p = {r.p_value:.3g}, n = {n:,}")
        for name, (formula, data) in rating_specs(d, x, quick).items():
            dd = data.dropna(subset=["log_rating_number"])
            res = smf.ols(formula, data=dd).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["parent_asin"])[0]})
            ci = res.conf_int()
            t = pd.DataFrame({"model": name, "term": res.params.index, "coef": res.params.values,
                              "p_value": res.pvalues.values, "n": int(res.nobs)})
            tables.append(t[~t["term"].str.startswith("C(")].assign(detector=det, form=form))
            for term in ai_terms(x):
                if term in res.params.index:
                    summary.append({"detector": det, "form": form, "model": name,
                                    "term": term, "outcome": "rating (stars)",
                                    "estimate": res.params[term], "low": ci.loc[term, 0],
                                    "high": ci.loc[term, 1], "p_value": res.pvalues[term],
                                    "n": int(res.nobs), "note": ""})
                    print(f"{det} {form} {name} {term}: {res.params[term]:+.4f} stars, "
                          f"p = {res.pvalues[term]:.3g}")


def diagnostics(d, det):
    pre = d[d["post_chatgpt"] == 0]
    return {
        "detector": det, "n": len(d),
        "flagged_pre": d.loc[d["post_chatgpt"] == 0, "ai_flag"].mean(),
        "flagged_post": d.loc[d["post_chatgpt"] == 1, "ai_flag"].mean(),
        "corr_score_rating_pre": pre["ai_score"].corr(pre["rating"], method="spearman"),
        "corr_score_loglen_pre": pre["ai_score"].corr(pre["log_words"], method="spearman"),
        "corr_score_votes_pre": pre["ai_score"].corr(pre["helpful_vote"], method="spearman"),
    }


def fmt_p(p):
    if pd.isna(p):
        return "n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def markdown(summary, diag):
    s = summary.copy()
    lines = ["# Sub-problem B rerun with three detectors (b07)", "",
             "Main sample, reviews of 30+ words. Score: effect per +0.1 of the detector score. "
             "Flag: flagged vs not flagged. Votes: negative binomial IRR (below 1 = fewer votes), "
             "SEs clustered by product. Ratings: OLS, stars, month fixed effects.", "",
             "A's detector (lama): raw score p_A; flag at A's 1%-FPR threshold.", ""]
    rows = [("H1 votes, all reviews", "H1_base", "helpful"),
            ("H1 votes, pre-ChatGPT only (placebo)", "H1_placebo_pre_only", "helpful"),
            ("H1 votes, post-ChatGPT only", "H1_post_only", "helpful"),
            ("H1 votes, AI x post interaction", "H1_interaction_month_fe", "helpful"),
            ("H1 votes, + 7 style controls", "H1_style_controls", "helpful"),
            ("H2 stars, all reviews", "H2_base", "rating"),
            ("H2 stars, pre-ChatGPT only (placebo)", "H2_placebo_pre_only", "rating"),
            ("H2 stars, post-ChatGPT only", "H2_post_only", "rating"),
            ("H2 stars, AI x post interaction", "H2_interaction", "rating"),
            ("H2 stars, + 7 style controls", "H2_style_controls", "rating")]
    for form in ("score", "flag"):
        lines += [f"## {form.capitalize()}", "",
                  "| Model | Fakespot | HC3 | A (lama) |", "| --- | --- | --- | --- |"]
        for label, model, outc in rows:
            cells = []
            for det in DETECTORS:
                q = s[(s.detector == det) & (s.form == form) & (s.model == model)
                      & s.outcome.str.startswith(outc)]
                if "interaction" in model:
                    q = q[q.term.str.contains(":post_chatgpt")]
                else:
                    q = q[~q.term.str.contains(":")]
                if q.empty or q.iloc[0]["estimate"] != q.iloc[0]["estimate"]:
                    cells.append("n/a")
                    continue
                r = q.iloc[0]
                est = f"{r.estimate:.3f}" if outc == "helpful" else f"{r.estimate:+.3f}"
                cells.append(f"{est} ({r.low:.3f} to {r.high:.3f}), {fmt_p(r.p_value)}")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Diagnostics", "", "| Detector | Flagged before | Flagged after | "
              "Spearman with rating (pre) | with log length (pre) | with votes (pre) |",
              "| --- | --- | --- | --- | --- | --- |"]
    for _, r in diag.iterrows():
        lines.append(f"| {r.detector} | {r.flagged_pre:.2%} | {r.flagged_post:.2%} | "
                     f"{r.corr_score_rating_pre:.3f} | {r.corr_score_loglen_pre:.3f} | "
                     f"{r.corr_score_votes_pre:.3f} |")
    return "\n".join(lines) + "\n"


def run(base, hc3, lama, quick=False):
    base = add_style(base)
    tables, summary, diag = [], [], []
    for det in DETECTORS:
        d = with_detector(base, hc3, lama, det)
        print(f"\n== {det}: {len(d):,} reviews, {int(d['ai_flag'].sum()):,} flagged")
        diag.append(diagnostics(d, det))
        run_detector(d, det, quick, tables, summary)
    return (pd.concat(tables) if tables else pd.DataFrame(),
            pd.DataFrame(summary), pd.DataFrame(diag))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    base = load_table(DATA / "b_analysis.parquet")
    hc3 = load_table(RESULTS / "scores" / "b_scores_hc3.parquet")
    lama = load_lama(RESULTS / "a" / "a15_handoff_for_B.csv")
    models, summary, diag = run(base, hc3, lama, args.quick)
    models.round(4).to_csv(RESULTS / "b07_models.csv", index=False)
    summary.round(4).to_csv(RESULTS / "b07_summary.csv", index=False)
    diag.round(4).to_csv(RESULTS / "b07_diagnostics.csv", index=False)
    (RESULTS / "b07_table.md").write_text(markdown(summary, diag))
    print("\n" + markdown(summary, diag))


if __name__ == "__main__":
    main()
