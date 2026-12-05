"""Sub-problem B, step 6: is the vote penalty about AI use or about writing style?

Two checks, suggested by Student A:

1. Placebo. Before 30 Nov 2022 almost no review can be AI-written, so a
   detector score there measures "AI-like style" only. If the vote penalty
   (H1) and the rating link (H2) are as large before ChatGPT as after, they
   reflect style, not AI use. If they are larger after, part of the effect
   is AI use.
2. Style controls. Re-estimate H1 and H2 with measures of writing style
   added; if the AI-score effect shrinks a lot, style explains it.

Style measures (computed from the review text, no extra packages):
  avg_word_len      mean characters per word
  avg_sent_len      mean words per sentence
  punct_rate        punctuation marks per word
  exclaim_rate      exclamation marks per word
  first_person      share of words that are I/me/my/mine/myself
  flesch            Flesch reading ease (syllables estimated by vowel groups)
  mattr             lexical diversity (already in the table)

Both detectors are run (Fakespot primary, HC3 robustness).

Writes to results/:
  b_style_placebo_models.csv   all terms, all models
  b_style_placebo_summary.csv  the AI-score effect per model and detector

Usage:
    python src/b06_style_placebo.py
"""

import re

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from config import DATA, RESULTS
from io_utils import load_table
from models import CONTROLS, irr_table, nb_fit

WORD_RE = re.compile(r"[A-Za-z']+")
SENT_RE = re.compile(r"[.!?]+")
PUNCT_RE = re.compile(r"[^\w\s]")
VOWELS_RE = re.compile(r"[aeiouy]+")
FIRST = {"i", "me", "my", "mine", "myself"}
STYLE = "avg_word_len + avg_sent_len + punct_rate + exclaim_rate + first_person + flesch + mattr"
RATING_CONTROLS = "log_words + verified + has_photo + title_words + log_rating_number"


def style_features(text):
    words = WORD_RE.findall(text)
    n = max(len(words), 1)
    sents = max(len([s for s in SENT_RE.split(text) if s.strip()]), 1)
    syll = sum(max(len(VOWELS_RE.findall(w.lower())), 1) for w in words)
    return {
        "avg_word_len": sum(len(w) for w in words) / n,
        "avg_sent_len": n / sents,
        "punct_rate": len(PUNCT_RE.findall(text)) / n,
        "exclaim_rate": text.count("!") / n,
        "first_person": sum(w.lower() in FIRST for w in words) / n,
        "flesch": 206.835 - 1.015 * (n / sents) - 84.6 * (syll / n),
    }


def with_detector(base, hc3, detector):
    d = base.copy()
    if detector == "hc3":
        d = d.drop(columns=["ai_score"]).merge(hc3, on="review_id", how="inner")
    d["ai10"] = d["ai_score"] * 10
    return d


def main():
    RESULTS.mkdir(exist_ok=True)
    base = load_table(DATA / "b_analysis.parquet")
    feats = pd.DataFrame([style_features(t) for t in base["text"]], index=base.index)
    base = pd.concat([base, feats], axis=1)
    # standardise style measures so their scales do not matter
    for c in ["avg_word_len", "avg_sent_len", "punct_rate", "exclaim_rate",
              "first_person", "flesch", "mattr"]:
        base[c] = (base[c] - base[c].mean()) / base[c].std()
    hc3 = load_table(RESULTS / "scores" / "b_scores_hc3.parquet")

    tables, summary = [], []
    for det in ("fakespot", "hc3"):
        d = with_detector(base, hc3, det)
        pre, post = d[d["post_chatgpt"] == 0], d[d["post_chatgpt"] == 1]
        votes = {
            "V1_pre_only": (f"helpful_vote ~ ai10 + {CONTROLS} + log_age", pre),
            "V2_post_only": (f"helpful_vote ~ ai10 + {CONTROLS} + log_age", post),
            "V3_interaction_month_fe": (f"helpful_vote ~ ai10 * post_chatgpt + {CONTROLS} + C(month)", d),
            "V4_style_controls": (f"helpful_vote ~ ai10 + {CONTROLS} + {STYLE} + log_age", d),
            "V5_style_controls_pre_only": (f"helpful_vote ~ ai10 + {CONTROLS} + {STYLE} + log_age", pre),
        }
        for name, (formula, data) in votes.items():
            try:
                res, n = nb_fit(formula, data)
            except Exception as e:  # report and keep going
                print(f"{det} {name}: FAILED ({type(e).__name__}: {e})")
                continue
            t = irr_table(res, name, n).assign(detector=det)
            tables.append(t)
            for term in ("ai10", "ai10:post_chatgpt"):
                if term in set(t["term"]):
                    r = t[t["term"] == term].iloc[0]
                    summary.append({"detector": det, "model": name, "term": term,
                                    "outcome": "helpful_vote (IRR)", "estimate": r.irr,
                                    "low": r.irr_low, "high": r.irr_high,
                                    "p_value": r.p_value, "n": n})
                    print(f"{det} {name} {term}: IRR = {r.irr:.3f} [{r.irr_low:.3f}, "
                          f"{r.irr_high:.3f}], p = {r.p_value:.3g}, n = {n:,}")

        ratings = {
            "R1_pre_only": (f"rating ~ ai10 + {RATING_CONTROLS} + C(month)", pre),
            "R2_post_only": (f"rating ~ ai10 + {RATING_CONTROLS} + C(month)", post),
            "R3_style_controls": (f"rating ~ ai10 + {RATING_CONTROLS} + {STYLE} + C(month)", d),
        }
        for name, (formula, data) in ratings.items():
            dd = data.dropna(subset=["log_rating_number"])
            res = smf.ols(formula, data=dd).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["parent_asin"])[0]})
            lo, hi = res.conf_int().loc["ai10"]
            summary.append({"detector": det, "model": name, "term": "ai10",
                            "outcome": "rating (stars)", "estimate": res.params["ai10"],
                            "low": lo, "high": hi, "p_value": res.pvalues["ai10"],
                            "n": int(res.nobs)})
            print(f"{det} {name}: {res.params['ai10']:+.4f} stars [{lo:+.4f}, {hi:+.4f}], "
                  f"p = {res.pvalues['ai10']:.3g}")

    if tables:
        pd.concat(tables).round(4).to_csv(RESULTS / "b_style_placebo_models.csv", index=False)
    out = pd.DataFrame(summary)
    out.round(4).to_csv(RESULTS / "b_style_placebo_summary.csv", index=False)
    print("\nSummary:\n" + out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
