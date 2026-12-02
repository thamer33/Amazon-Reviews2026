"""Sub-problem B, step 2: build the analysis variables.

Joins a review set (main sample, panel or unverified booster), product
metadata and AI scores into one review-level table
(data/b_analysis<suffix>.parquet) and writes:
  results/b_codebook.csv              one row per variable: name, meaning, source
  results/b_descriptives<suffix>.csv  mean / sd / min / max for each variable
  results/b_pre_post<suffix>.csv      key variables before vs after ChatGPT
The suffix is empty for the main sample, else _panel or _unverified.

Review age is measured from one fixed date (WINDOW_END + 1 day) for every
review set, so ages are comparable when sets are pooled.

Only reviews with >= MIN_WORDS words enter the analysis table, because
only those were scored.

Usage:
    python src/b02_build_variables.py --detector fakespot
    python src/b02_build_variables.py --detector fakespot --dataset panel
"""

import argparse
import re

import numpy as np
import pandas as pd

from config import (DATA, DATASETS, META_EXTRA_FILE, META_FILE, MIN_WORDS,
                    RESULTS, WINDOW_END, tag)
from io_utils import load_table, save_table

WORD_RE = re.compile(r"[a-z']+")

CODEBOOK = [
    # name, meaning, role
    ("helpful_vote", "Helpful (up)votes the review received", "dependent (H1)"),
    ("rating", "Star rating 1-5", "dependent (H2) / control"),
    ("ai_score", "Detector probability that the review is AI-written (0-1)", "main predictor"),
    ("ai_flag", "1 if ai_score >= 0.5", "main predictor (binary)"),
    ("post_chatgpt", "1 if posted on/after 2022-11-30", "period"),
    ("n_words", "Words in review text", "control"),
    ("log_words", "log(1 + n_words)", "control"),
    ("rating_extremity", "|rating - 3| (0, 1 or 2)", "control"),
    ("verified", "1 if verified purchase", "control / moderator"),
    ("has_photo", "1 if the review includes at least one photo", "control"),
    ("review_age_days", "Days between posting and the dataset's last review date", "control (vote exposure)"),
    ("log_age", "log(1 + review_age_days)", "control"),
    ("root_ttr", "Lexical diversity: unique words / sqrt(words); rises with length", "descriptive only"),
    ("mattr", "Lexical diversity: moving-average type-token ratio, 25-word window; length-robust", "outcome for within-reviewer test"),
    ("title_words", "Words in the review title", "control"),
    ("price", "Product price in USD (metadata; often missing)", "control"),
    ("log_rating_number", "log(1 + product's total ratings) - product popularity", "control"),
    ("parent_asin", "Product id", "fixed effect"),
    ("month", "Year-month of posting", "time fixed effect"),
    ("user_both_periods", "1 if the reviewer has reviews both before and after ChatGPT in the sample", "within-reviewer subset"),
]


def root_ttr(text):
    words = WORD_RE.findall(text.lower())
    return len(set(words)) / np.sqrt(len(words)) if words else np.nan


def mattr(text, window=25):
    """Moving-average type-token ratio (Covington & McFall 2010)."""
    w = WORD_RE.findall(text.lower())
    if len(w) < window:
        return len(set(w)) / len(w) if w else np.nan
    counts, uniq, total = {}, 0, 0.0
    for i, word in enumerate(w):
        counts[word] = counts.get(word, 0) + 1
        if counts[word] == 1:
            uniq += 1
        if i >= window:
            old = w[i - window]
            counts[old] -= 1
            if counts[old] == 0:
                uniq -= 1
        if i >= window - 1:
            total += uniq / window
    return total / (len(w) - window + 1)


def load_meta():
    parts = [load_table(META_FILE)]
    if META_EXTRA_FILE.exists():
        parts.append(load_table(META_EXTRA_FILE))
    return pd.concat(parts).drop_duplicates("parent_asin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="fakespot")
    ap.add_argument("--dataset", choices=DATASETS, default="sample")
    args = ap.parse_args()
    sfx = tag(args.dataset)

    df = load_table(DATASETS[args.dataset])
    meta = load_meta()
    scores = load_table(RESULTS / "scores" / f"b_scores_{args.detector}{sfx}.parquet")

    df["n_words"] = df["text"].str.split().str.len()
    df = df[df["n_words"] >= MIN_WORDS].merge(scores, on="review_id", how="inner")
    print(f"{len(df):,} scored reviews with >= {MIN_WORDS} words")

    df = df.merge(meta[["parent_asin", "price", "rating_number"]],
                  on="parent_asin", how="left")

    # ---- variables ---------------------------------------------------------
    df["ai_flag"] = (df["ai_score"] >= 0.5).astype(int)
    df["post_chatgpt"] = df["post_chatgpt"].astype(int)
    df["log_words"] = np.log1p(df["n_words"])
    df["rating_extremity"] = (df["rating"] - 3).abs()
    df["verified"] = df["verified_purchase"].astype(int)
    df["has_photo"] = (df["n_images"] > 0).astype(int)
    ref_date = pd.Timestamp(WINDOW_END) + pd.Timedelta(days=1)
    df["review_age_days"] = (ref_date - df["date"]).dt.days
    df["log_age"] = np.log1p(df["review_age_days"])
    df["root_ttr"] = df["text"].map(root_ttr)
    df["mattr"] = df["text"].map(mattr)
    df["source"] = args.dataset
    if "sample_weight" not in df:
        df["sample_weight"] = np.nan
    df["title_words"] = df["title"].str.split().str.len().fillna(0)
    df["log_rating_number"] = np.log1p(df["rating_number"])
    periods = df.groupby("user_id")["post_chatgpt"].nunique()
    df["user_both_periods"] = df["user_id"].map(periods == 2).astype(int)

    keep = [c for c, _, _ in CODEBOOK] + ["review_id", "user_id", "date",
                                          "sample_weight", "source", "text"]
    out = df[keep]
    save_table(out, DATA / f"b_analysis{sfx}.parquet")

    # ---- documentation and first look --------------------------------------
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(CODEBOOK, columns=["variable", "meaning", "role"]).to_csv(
        RESULTS / "b_codebook.csv", index=False)

    numeric = out.select_dtypes("number").drop(columns=["review_id", "sample_weight"])
    desc = numeric.describe().T[["count", "mean", "std", "min", "50%", "max"]]
    desc.round(3).to_csv(RESULTS / f"b_descriptives{sfx}.csv")

    pre_post = out.groupby("post_chatgpt")[
        ["ai_score", "ai_flag", "helpful_vote", "rating", "n_words",
         "mattr", "verified", "has_photo"]].mean().T
    pre_post.columns = ["before_chatgpt", "after_chatgpt"]
    pre_post.round(4).to_csv(RESULTS / f"b_pre_post{sfx}.csv")

    print(desc.round(3).to_string())
    print("\nBefore vs after ChatGPT:\n" + pre_post.round(4).to_string())
    print(f"\nReviewers active in both periods: "
          f"{out.loc[out.user_both_periods == 1, 'user_id'].nunique():,}")
    print(f"Products with 2+ reviews (usable for product fixed effects): "
          f"{(out.parent_asin.value_counts() >= 2).sum():,}")


if __name__ == "__main__":
    main()
