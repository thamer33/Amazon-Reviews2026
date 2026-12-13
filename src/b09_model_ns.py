"""Sub-problem B, step 9: reviews and products (clusters) behind every model.

No model is fitted. For each sample used in b07 (main sample) and b08 (H1a
pooled, H3 panel) this counts the reviews and the distinct products
(parent_asin, the cluster variable) or reviewers, after the same filters as
the models: reviews of 30+ words with a detector score and a product rating
count. It also records the statsmodels version used.

Reads:  data/b_analysis.parquet, data/b_analysis_unverified.parquet,
        data/b_analysis_panel.parquet (built by b02)
Writes: results/b09_model_ns.csv, results/b09_versions.json

Usage:
    python src/b09_model_ns.py
"""

import json
import platform

import pandas as pd
import statsmodels

from config import DATA, RESULTS
from io_utils import load_table

SENSITIVITY_END = pd.Timestamp("2023-03-31") + pd.Timedelta(days=1)


def count(rows, name, d, cluster="parent_asin"):
    d = d.dropna(subset=["log_rating_number"])
    rows.append({"sample": name, "reviews": len(d),
                 "clusters": int(d[cluster].nunique()), "cluster_var": cluster})


def main():
    main_s = load_table(DATA / "b_analysis.parquet")
    unver = load_table(DATA / "b_analysis_unverified.parquet")
    panel = load_table(DATA / "b_analysis_panel.parquet")

    rows = []
    count(rows, "main: all", main_s)
    count(rows, "main: pre-ChatGPT", main_s[main_s["post_chatgpt"] == 0])
    count(rows, "main: post-ChatGPT", main_s[main_s["post_chatgpt"] == 1])
    count(rows, "main: until March 2023", main_s[main_s["date"] < SENSITIVITY_END])
    # as in b04/b08: a review in both the main sample and the booster is kept once
    pooled = (pd.concat([main_s.assign(source="main"), unver.assign(source="unverified")],
                        ignore_index=True)
              .drop_duplicates(["user_id", "text"], keep="first"))
    count(rows, "H1a pooled", pooled)
    count(rows, "H1a verified only", pooled[pooled["verified"] == 1])
    count(rows, "H1a unverified only", pooled[pooled["verified"] == 0])
    count(rows, "H3 panel", panel, cluster="user_id")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "b09_model_ns.csv", index=False)
    print(out.to_string(index=False))
    versions = {"python": platform.python_version(), "pandas": pd.__version__,
                "statsmodels": statsmodels.__version__}
    (RESULTS / "b09_versions.json").write_text(json.dumps(versions, indent=2))
    print(versions)


if __name__ == "__main__":
    main()
