"""Step 4 (shared): export the samples as plain CSV files for Student A.

Writes three gzip-compressed CSV files to exports/ (not tracked by git),
one per review set, with every review in the set (all lengths) and the
detector scores where they exist (reviews of 30+ words):

  exports/main_sample.csv.gz   the shared 148,158-review sample
  exports/unverified.csv.gz    the unverified booster
  exports/panel.csv.gz         the 5,000-reviewer panel

Columns: review_id, user_id, parent_asin, asin, timestamp, date, month,
post_chatgpt, rating, title, text, n_words, helpful_vote,
verified_purchase, n_images, sample_weight, fakespot_score, hc3_score.
review_id matches the ids used in results/ and results/scores/.

Plus exports/README.txt describing the files.

Usage:
    python src/s04_export_for_a.py
"""

import pandas as pd

from config import DATASETS, RESULTS, ROOT, SEED, tag
from io_utils import load_table

OUT = ROOT / "exports"
NAMES = {"sample": "main_sample", "unverified": "unverified", "panel": "panel"}
COLS = ["review_id", "user_id", "parent_asin", "asin", "timestamp", "date", "month",
        "post_chatgpt", "rating", "title", "text", "n_words", "helpful_vote",
        "verified_purchase", "n_images", "sample_weight", "fakespot_score", "hc3_score"]


def scores(detector, dataset):
    p = RESULTS / "scores" / f"b_scores_{detector}{tag(dataset)}.parquet"
    if not p.exists():
        return None
    return load_table(p).rename(columns={"ai_score": f"{detector}_score"})


def main():
    OUT.mkdir(exist_ok=True)
    lines = []
    for ds, name in NAMES.items():
        if not DATASETS[ds].exists():
            print(f"skip {ds}: {DATASETS[ds]} not found")
            continue
        df = load_table(DATASETS[ds])
        df["n_words"] = df["text"].str.split().str.len()
        for det in ("fakespot", "hc3"):
            s = scores(det, ds)
            df = df.merge(s, on="review_id", how="left") if s is not None else df.assign(**{f"{det}_score": pd.NA})
        if "sample_weight" not in df:
            df["sample_weight"] = pd.NA
        df["post_chatgpt"] = df["post_chatgpt"].astype(int)
        df["verified_purchase"] = df["verified_purchase"].astype(int)
        path = OUT / f"{name}.csv.gz"
        df[COLS].to_csv(path, index=False, compression="gzip")
        mb = path.stat().st_size / 1e6
        info = (f"{path.name}: {len(df):,} reviews, {int((df['n_words'] >= 30).sum()):,} with 30+ words, "
                f"{df['fakespot_score'].notna().sum():,} Fakespot scores, "
                f"{df['hc3_score'].notna().sum():,} HC3 scores, {mb:.1f} MB")
        print(info)
        lines.append(info)

    (OUT / "README.txt").write_text(
        "Amazon Reviews 2023, Beauty & Personal Care, Jan 2021 - Sep 2023.\n"
        f"Built by src/s02_build_sample.py and src/s03_build_extra.py, seed {SEED}.\n\n"
        + "\n".join(lines) + "\n\n"
        "Columns: " + ", ".join(COLS) + "\n"
        "timestamp is in milliseconds; post_chatgpt = 1 from 2022-11-30.\n"
        "Detector scores (0-1, probability of AI) exist only for reviews of 30+ words.\n"
        "sample_weight re-weights the month-stratified samples to the population; the panel has none.\n")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
