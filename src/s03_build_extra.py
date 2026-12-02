"""Step 3 (sub-problem B): two extra samples drawn from the same raw file.

The main sample (s02) is a random draw, so it holds few reviewers who
wrote both before and after ChatGPT (502 in the first run) and few
unverified AI-flagged reviews. Two targeted samples fix that:

  panel       PANEL_USERS reviewers, chosen at random among everyone with
              at least one 30+ word review before AND after 2022-11-30.
              Up to PANEL_MAX_PER_PERIOD of their 30+ word reviews per
              period are kept (random, fixed seed), so heavy reviewers do
              not dominate. Used for H3 (within-reviewer change).

  unverified  ~UNVERIFIED_TARGET unverified 30+ word reviews, the same
              number per month. Pooled with the main sample for H1a.
              Over-sampling on a regressor (verified) does not bias a
              regression that conditions on it.

Three passes over the raw file (each ~10-20 min):
  1. users with a 30+ word post-ChatGPT review; unverified counts per month
  2. of those, users who also have a 30+ word pre-ChatGPT review
  3. collect the panel users' reviews and the unverified draw

Writes data/panel.parquet, data/unverified.parquet,
data/meta_extra.parquet and results/extra_samples_log.json.

Usage:
    python src/s03_build_extra.py
"""

import gzip
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import (CHATGPT_DATE, META_EXTRA_FILE, META_URL, PANEL_FILE,
                    PANEL_MAX_PER_PERIOD, PANEL_USERS, RAW, RESULTS, REVIEW_URL,
                    SEED, UNVERIFIED_FILE, UNVERIFIED_TARGET, MIN_WORDS,
                    WINDOW_END, WINDOW_START)
from io_utils import save_table

START_MS = int(pd.Timestamp(WINDOW_START).timestamp() * 1000)
END_MS = int((pd.Timestamp(WINDOW_END) + pd.Timedelta(days=1)).timestamp() * 1000)
CUT_MS = int(pd.Timestamp(CHATGPT_DATE).timestamp() * 1000)


def month_of(ts_ms):
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m")


def iter_long_reviews(path):
    """Yield (timestamp_ms, record, text) for 30+ word reviews in the window."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ts = r.get("timestamp")
            if ts is None or not (START_MS <= ts < END_MS):
                continue
            text = (r.get("text") or "").strip()
            if len(text.split()) < MIN_WORDS:
                continue
            yield ts, r, text


def row(ts, r, text):
    return {
        "user_id": r.get("user_id"),
        "asin": r.get("asin"),
        "parent_asin": r.get("parent_asin"),
        "timestamp": ts,
        "month": month_of(ts),
        "rating": r.get("rating"),
        "title": r.get("title") or "",
        "text": text,
        "helpful_vote": r.get("helpful_vote", 0),
        "verified_purchase": bool(r.get("verified_purchase")),
        "n_images": len(r.get("images") or []),
    }


def finish(df, name):
    df = df.drop_duplicates(["user_id", "parent_asin", "text"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
    df["post_chatgpt"] = df["date"] >= pd.Timestamp(CHATGPT_DATE)
    df.insert(0, "review_id", np.arange(len(df)))
    df.insert(1, "source", name)
    return df


def main():
    review_path = RAW / REVIEW_URL.rsplit("/", 1)[-1]
    meta_path = RAW / META_URL.rsplit("/", 1)[-1]
    rng = np.random.default_rng(SEED)

    # ---- pass 1 ---------------------------------------------------------------
    print("Pass 1/3: post-ChatGPT reviewers and unverified counts ...")
    post_users, unv_counts = set(), {}
    for i, (ts, r, _) in enumerate(iter_long_reviews(review_path)):
        if ts >= CUT_MS:
            post_users.add(r.get("user_id"))
        if not r.get("verified_purchase"):
            m = month_of(ts)
            unv_counts[m] = unv_counts.get(m, 0) + 1
        if i % 1_000_000 == 0 and i:
            print(f"  {i:,} long reviews read")
    print(f"{len(post_users):,} users with a post-ChatGPT 30+ word review")

    # ---- pass 2 ---------------------------------------------------------------
    print("Pass 2/3: which of them also wrote before ChatGPT ...")
    both = set()
    for ts, r, _ in iter_long_reviews(review_path):
        if ts < CUT_MS and r.get("user_id") in post_users:
            both.add(r.get("user_id"))
    del post_users
    both = sorted(both)  # sorted so the draw is reproducible
    chosen = set(rng.choice(both, size=min(PANEL_USERS, len(both)), replace=False))
    print(f"{len(both):,} users active in both periods; {len(chosen):,} chosen")

    unv_counts = pd.Series(unv_counts).sort_index()
    keep_prob = ((UNVERIFIED_TARGET / len(unv_counts)) / unv_counts).clip(upper=1.0)

    # ---- pass 3 ---------------------------------------------------------------
    print("Pass 3/3: collecting reviews ...")
    panel_rows, unv_rows = [], []
    for ts, r, text in iter_long_reviews(review_path):
        if r.get("user_id") in chosen:
            panel_rows.append(row(ts, r, text))
        if not r.get("verified_purchase") and rng.random() < keep_prob[month_of(ts)]:
            unv_rows.append(row(ts, r, text))

    # cap reviews per user per period, at random
    panel = pd.DataFrame(panel_rows)
    panel["period"] = panel["timestamp"] >= CUT_MS
    panel = (panel.sample(frac=1, random_state=SEED)
                  .groupby(["user_id", "period"]).head(PANEL_MAX_PER_PERIOD)
                  .drop(columns="period").sort_values("timestamp"))
    panel = finish(panel, "panel")
    save_table(panel, PANEL_FILE)

    unv = finish(pd.DataFrame(unv_rows), "unverified")
    sampled = unv.groupby("month").size()
    unv["sample_weight"] = unv["month"].map(unv_counts / sampled)
    save_table(unv, UNVERIFIED_FILE)

    # ---- metadata for every product in the two samples -----------------------
    wanted = set(panel["parent_asin"]) | set(unv["parent_asin"])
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
    save_table(pd.DataFrame(meta), META_EXTRA_FILE)

    log = {
        "users_both_periods_in_population": len(both),
        "panel_users": int(panel["user_id"].nunique()),
        "panel_reviews": int(len(panel)),
        "panel_reviews_pre": int((~panel["post_chatgpt"]).sum()),
        "panel_reviews_post": int(panel["post_chatgpt"].sum()),
        "unverified_long_reviews_in_population": int(unv_counts.sum()),
        "unverified_sample": int(len(unv)),
        "products_with_meta": len(meta),
        "seed": SEED,
    }
    print(json.dumps(log, indent=2))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "extra_samples_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
