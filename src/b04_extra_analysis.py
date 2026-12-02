"""Sub-problem B, step 4: analyses that need the extra samples (s03).

H1a (does the verified badge soften the AI penalty?), pooled data:
  main sample + unverified booster, duplicates removed (main sample wins).
  M5  ai10 x verified + controls + log_age + source
  M6  ai10 x verified + controls + month effects + source
  M7  M5 on reviews up to 2023-03-31
  M8a / M8b  ai10 effect estimated separately for verified / unverified
  -> results/b_h1a_pooled.csv

H3 (do the same reviewers change after ChatGPT?), panel sample:
  1. per-user means before vs after, Wilcoxon signed-rank
     -> results/b_within_panel.csv
  2. reviewer fixed-effects regressions (within-user demeaning) of each
     outcome on post_chatgpt, SEs clustered by reviewer
     -> results/b_panel_fe.csv

Usage:
    python src/b04_extra_analysis.py
"""

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import DATA, RESULTS
from io_utils import load_table
from models import CONTROLS, run_nb_specs, within_reviewer

SENSITIVITY_END = pd.Timestamp("2023-03-31") + pd.Timedelta(days=1)
PANEL_OUTCOMES = ["ai_score", "ai_flag", "n_words", "mattr", "rating"]


def h1a_pooled():
    main = load_table(DATA / "b_analysis.parquet")
    extra = load_table(DATA / "b_analysis_unverified.parquet")
    df = (pd.concat([main, extra], ignore_index=True)
            .drop_duplicates(["user_id", "text"], keep="first"))
    df["ai10"] = df["ai_score"] * 10
    unv = df[df["verified"] == 0]
    info = {
        "pooled_reviews": int(len(df)),
        "unverified_reviews": int(len(unv)),
        "unverified_ai_flagged": int(unv["ai_flag"].sum()),
        "main_sample_unverified_ai_flagged": int(
            main.loc[main["verified"] == 0, "ai_flag"].sum()),
    }
    print(json.dumps(info, indent=2))

    no_verified = CONTROLS.replace(" + verified", "")
    early = df[df["date"] < SENSITIVITY_END]
    specs = {
        "M5_pooled": (f"helpful_vote ~ ai10 * verified + {CONTROLS} + log_age + C(source)", df),
        "M6_pooled_month_fe": (f"helpful_vote ~ ai10 * verified + {CONTROLS} + C(month) + C(source)", df),
        "M7_pooled_until_2023_03": (f"helpful_vote ~ ai10 * verified + {CONTROLS} + log_age + C(source)", early),
        "M8a_verified_only": (f"helpful_vote ~ ai10 + {no_verified} + log_age", df[df["verified"] == 1]),
        "M8b_unverified_only": (f"helpful_vote ~ ai10 + {no_verified} + log_age + C(source)", unv),
    }
    run_nb_specs(specs, RESULTS / "b_h1a_pooled.csv")
    return info


def panel_fe(df):
    """Reviewer fixed effects via within-user demeaning; SEs clustered by user."""
    rows = []
    g = df.groupby("user_id")
    x = df["post_chatgpt"] - g["post_chatgpt"].transform("mean")
    for y in PANEL_OUTCOMES:
        d = df[y] - g[y].transform("mean")
        ok = d.notna() & x.notna()
        res = sm.OLS(d[ok], x[ok]).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(df.loc[ok, "user_id"])[0]})
        lo, hi = res.conf_int().iloc[0]
        rows.append({"outcome": y, "post_chatgpt_effect": res.params.iloc[0],
                     "low": lo, "high": hi, "p_value": res.pvalues.iloc[0],
                     "reviews": int(ok.sum()), "users": int(df.loc[ok, "user_id"].nunique())})
    return pd.DataFrame(rows)


def h3_panel():
    df = load_table(DATA / "b_analysis_panel.parquet")
    df = df[df["user_both_periods"] == 1]
    within = within_reviewer(df, PANEL_OUTCOMES)
    within.round(4).to_csv(RESULTS / "b_within_panel.csv", index=False)
    print("\nPanel, same users before vs after:\n" + within.round(4).to_string(index=False))

    fe = panel_fe(df)
    fe.round(4).to_csv(RESULTS / "b_panel_fe.csv", index=False)
    print("\nPanel, reviewer fixed effects:\n" + fe.round(4).to_string(index=False))
    return {"panel_users_analysed": int(df["user_id"].nunique()),
            "panel_reviews_analysed": int(len(df))}


def main():
    RESULTS.mkdir(exist_ok=True)
    log = {"h1a": h1a_pooled(), "h3": h3_panel()}
    (RESULTS / "b04_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
