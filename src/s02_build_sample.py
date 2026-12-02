"""Step 2 (shared): build the common sample both students analyse.

Cleaning rules (agree on these with your partner):
  1. Keep reviews posted between WINDOW_START and WINDOW_END.
  2. Drop reviews whose text is empty.
  3. Drop exact duplicates of (user_id, parent_asin, text).
  4. Stratify by month: every month gets about the same number of
     reviews, so monthly AI-share estimates are equally precise.
     `sample_weight` (= reviews in that month / sampled in that month)
     lets you re-weight back to the real population.

The full review file is far too large for memory, so it is read twice
in chunks:
  pass 1 counts reviews per month,
  pass 2 keeps each review with probability target_per_month / count.

Usage:
    python src/s02_build_sample.py
    python src/s02_build_sample.py --target 20000   # quick test
"""

import argparse
import gzip
import json

import numpy as np
import pandas as pd

from config import (CHATGPT_DATE, META_FILE, META_URL, RAW, RESULTS,
                    REVIEW_URL, SAMPLE_FILE, SAMPLE_TARGET, SEED, WINDOW_END, WINDOW_START)
from io_utils import save_table

START_MS = int(pd.Timestamp(WINDOW_START).timestamp() * 1000)
# include the whole last day
END_MS = int((pd.Timestamp(WINDOW_END) + pd.Timedelta(days=1)).timestamp() * 1000)


def iter_reviews(path):
    """Yield (timestamp_ms, record) for reviews inside the window."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ts = r.get("timestamp")
            if ts is None or not (START_MS <= ts < END_MS):
                continue
            yield ts, r


def month_of(ts_ms):
    return pd.Timestamp(ts_ms, unit="ms").strftime("%Y-%m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=SAMPLE_TARGET)
    args = ap.parse_args()

    review_path = RAW / REVIEW_URL.rsplit("/", 1)[-1]
    meta_path = RAW / META_URL.rsplit("/", 1)[-1]

    # ---- pass 1: count per month ------------------------------------------
    print("Pass 1/2: counting reviews per month ...")
    counts = {}
    for i, (ts, _) in enumerate(iter_reviews(review_path)):
        m = month_of(ts)
        counts[m] = counts.get(m, 0) + 1
        if i % 1_000_000 == 0 and i:
            print(f"  {i:,} reviews in window so far")
    counts = pd.Series(counts).sort_index()
    per_month = args.target / len(counts)
    keep_prob = (per_month / counts).clip(upper=1.0)
    print(f"{counts.sum():,} reviews in window over {len(counts)} months; "
          f"target ~{per_month:,.0f} per month")

    # ---- pass 2: Bernoulli sample per month --------------------------------
    print("Pass 2/2: sampling ...")
    rng = np.random.default_rng(SEED)
    rows = []
    for ts, r in iter_reviews(review_path):
        m = month_of(ts)
        if rng.random() >= keep_prob[m]:
            continue
        text = (r.get("text") or "").strip()
        if not text:
            continue
        rows.append({
            "user_id": r.get("user_id"),
            "asin": r.get("asin"),
            "parent_asin": r.get("parent_asin"),
            "timestamp": ts,
            "month": m,
            "rating": r.get("rating"),
            "title": r.get("title") or "",
            "text": text,
            "helpful_vote": r.get("helpful_vote", 0),
            "verified_purchase": bool(r.get("verified_purchase")),
            "n_images": len(r.get("images") or []),
        })
    df = pd.DataFrame(rows)
    before = len(df)
    df = df.drop_duplicates(["user_id", "parent_asin", "text"]).reset_index(drop=True)
    print(f"Dropped {before - len(df):,} duplicate reviews")

    df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
    df["post_chatgpt"] = df["date"] >= pd.Timestamp(CHATGPT_DATE)
    sampled = df.groupby("month").size()
    df["sample_weight"] = df["month"].map(counts / sampled)
    df.insert(0, "review_id", np.arange(len(df)))
    save_table(df, SAMPLE_FILE)

    # ---- minimal metadata for sampled products -----------------------------
    print("Reading metadata for sampled products ...")
    wanted = set(df["parent_asin"])
    meta = []
    with gzip.open(meta_path, "rt", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            if m.get("parent_asin") in wanted:
                meta.append({
                    "parent_asin": m["parent_asin"],
                    "product_title": m.get("title"),
                    "store": m.get("store"),
                    "price": pd.to_numeric(m.get("price"), errors="coerce"),
                    "average_rating": m.get("average_rating"),
                    "rating_number": m.get("rating_number"),
                })
    save_table(pd.DataFrame(meta), META_FILE)

    # ---- log what was built --------------------------------------------------
    log = {
        "reviews_in_window": int(counts.sum()),
        "months": int(len(counts)),
        "sample_size": int(len(df)),
        "pre_chatgpt": int((~df["post_chatgpt"]).sum()),
        "post_chatgpt": int(df["post_chatgpt"].sum()),
        "products_in_sample": int(df["parent_asin"].nunique()),
        "products_with_meta": int(len(meta)),
        "seed": SEED,
    }
    print(json.dumps(log, indent=2))
    # logs go to results/ so they are tracked in git (reproducibility record)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "sample_log.json").write_text(json.dumps(log, indent=2))
    counts.rename("reviews_in_window").to_csv(RESULTS / "month_counts.csv")


if __name__ == "__main__":
    main()
