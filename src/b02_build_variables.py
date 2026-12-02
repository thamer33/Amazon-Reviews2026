"""Sub-problem B, step 2: build the analysis variables.

Joins the shared sample, product metadata and AI scores into one
review-level table (data/b_analysis.parquet) and writes:
  results/b_codebook.csv       one row per variable: name, meaning, source
  results/b_descriptives.csv   mean / sd / min / max for each variable
  results/b_pre_post.csv       key variables before vs after ChatGPT

Only reviews with >= MIN_WORDS words enter the analysis table, because
only those were scored.

Usage:
    python src/b02_build_variables.py --detector fakespot
"""

import argparse
import re

import numpy as np
import pandas as pd

from config import DATA, META_FILE, MIN_WORDS, RESULTS, SAMPLE_FILE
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
    ("root_ttr", "Lexical diversity: unique words / sqrt(words)", "outcome for within-reviewer test"),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="fakespot")
    args = ap.parse_args()

    df = load_table(SAMPLE_FILE)
    meta = load_table(META_FILE)
    scores = load_table(RESULTS / "scores" / f"b_scores_{args.detector}.parquet")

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
    last_date = df["date"].max()
    df["review_age_days"] = (last_date - df["date"]).dt.days
    df["log_age"] = np.log1p(df["review_age_days"])
    df["root_ttr"] = df["text"].map(root_ttr)
    df["title_words"] = df["title"].str.split().str.len().fillna(0)
    df["log_rating_number"] = np.log1p(df["rating_number"])
    periods = df.groupby("user_id")["post_chatgpt"].nunique()
    df["user_both_periods"] = df["user_id"].map(periods == 2).astype(int)

    keep = [c for c, _, _ in CODEBOOK] + ["review_id", "user_id", "date",
                                          "sample_weight", "text"]
    out = df[keep]
    save_table(out, DATA / "b_analysis.parquet")

    # ---- documentation and first look --------------------------------------
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(CODEBOOK, columns=["variable", "meaning", "role"]).to_csv(
        RESULTS / "b_codebook.csv", index=False)

    numeric = out.select_dtypes("number").drop(columns=["review_id", "sample_weight"])
    desc = numeric.describe().T[["count", "mean", "std", "min", "50%", "max"]]
    desc.round(3).to_csv(RESULTS / "b_descriptives.csv")

    pre_post = out.groupby("post_chatgpt")[
        ["ai_score", "ai_flag", "helpful_vote", "rating", "n_words",
         "root_ttr", "verified", "has_photo"]].mean().T
    pre_post.columns = ["before_chatgpt", "after_chatgpt"]
    pre_post.round(4).to_csv(RESULTS / "b_pre_post.csv")

    print(desc.round(3).to_string())
    print("\nBefore vs after ChatGPT:\n" + pre_post.round(4).to_string())
    print(f"\nReviewers active in both periods: "
          f"{out.loc[out.user_both_periods == 1, 'user_id'].nunique():,}")
    print(f"Products with 2+ reviews (usable for product fixed effects): "
          f"{(out.parent_asin.value_counts() >= 2).sum():,}")


if __name__ == "__main__":
    main()
