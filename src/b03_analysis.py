"""Sub-problem B, step 3: first analysis for the meeting.

Reads data/b_analysis.parquet (from b02) and writes to results/:

  b_nb_models.csv          H1: negative binomial models of helpful_vote
                           (incidence rate ratios with 95% CIs)
  b_rating_model.csv       H2: OLS of rating on ai_score
  b_within_reviewer.csv    same reviewers before vs after ChatGPT
  b_monthly_ai.csv         weighted monthly share of high-AI-score reviews
  fig_b_monthly_ai.png     that share over time, ChatGPT release marked
  fig_b_pre_post.png       key variables before vs after ChatGPT

Models (H1, dependent variable = helpful_vote):
  M1 base         ai_score + controls + log review age
  M2 month FE     ai_score + controls + month fixed effects (absorbs age)
  M3 moderators   M1 + ai_score x verified + ai_score x post_chatgpt
  M4 sensitivity  M1 on reviews up to 2023-03-31 only (the dataset thins
                  out from April 2023, and recent reviews have had little
                  time to collect votes)

Controls: log_words, rating, rating_extremity, verified, has_photo,
title_words, log_rating_number. Standard errors are clustered by
product. Product fixed effects are not used: most products have only one
review in the sample.

ai_score is rescaled to 0..10 (units of 0.1), so an IRR reads as the
change in expected votes for a 0.1 increase in AI likelihood.

Usage:
    python src/b03_analysis.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from config import CHATGPT_DATE, DATA, RESULTS
from io_utils import load_table

CONTROLS = ("log_words + rating + rating_extremity + verified + has_photo"
            " + title_words + log_rating_number")
SENSITIVITY_END = "2023-03-31"


def nb_fit(formula, df):
    """Negative binomial (NB2) with product-clustered standard errors."""
    d = df.dropna(subset=["log_rating_number"]).copy()
    groups = pd.factorize(d["parent_asin"])[0]
    model = smf.negativebinomial(formula, data=d)
    res = model.fit(disp=0, maxiter=200, cov_type="cluster",
                    cov_kwds={"groups": groups})
    return res, len(d)


def irr_table(res, name, n):
    ci = res.conf_int()
    out = pd.DataFrame({
        "model": name,
        "term": res.params.index,
        "coef": res.params.values,
        "irr": np.exp(res.params.values),
        "irr_low": np.exp(ci[0].values),
        "irr_high": np.exp(ci[1].values),
        "p_value": res.pvalues.values,
        "n": n,
    })
    keep = ~out["term"].str.startswith("C(month)")
    return out[keep]


def main():
    df = load_table(DATA / "b_analysis.parquet")
    df["ai10"] = df["ai_score"] * 10
    RESULTS.mkdir(exist_ok=True)
    print(f"{len(df):,} reviews in the analysis table")

    # ---- H1: helpful votes -------------------------------------------------
    specs = {
        "M1_base": (f"helpful_vote ~ ai10 + {CONTROLS} + log_age", df),
        "M2_month_fe": (f"helpful_vote ~ ai10 + {CONTROLS} + C(month)", df),
        "M3_moderators": (f"helpful_vote ~ ai10 * verified + ai10 * post_chatgpt"
                          f" + {CONTROLS} + log_age", df),
        "M4_until_2023_03": (f"helpful_vote ~ ai10 + {CONTROLS} + log_age",
                             df[df["date"] < pd.Timestamp(SENSITIVITY_END) + pd.Timedelta(days=1)]),
    }
    tables = []
    for name, (formula, data) in specs.items():
        try:
            res, n = nb_fit(formula, data)
            tables.append(irr_table(res, name, n))
            row = tables[-1].query("term == 'ai10'").iloc[0]
            print(f"{name}: IRR(ai +0.1) = {row.irr:.3f} "
                  f"[{row.irr_low:.3f}, {row.irr_high:.3f}], p = {row.p_value:.3g}, n = {n:,}")
        except Exception as e:  # report and keep going with the other models
            print(f"{name}: FAILED ({type(e).__name__}: {e})")
    if tables:
        pd.concat(tables).round(4).to_csv(RESULTS / "b_nb_models.csv", index=False)

    # ---- H2: rating ----------------------------------------------------------
    d = df.dropna(subset=["log_rating_number"])
    rating = smf.ols(
        "rating ~ ai10 + log_words + verified + has_photo + title_words"
        " + log_rating_number + C(month)", data=d,
    ).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["parent_asin"])[0]})
    ci = rating.conf_int()
    rt = pd.DataFrame({"term": rating.params.index, "coef": rating.params.values,
                       "low": ci[0].values, "high": ci[1].values,
                       "p_value": rating.pvalues.values})
    rt = rt[~rt["term"].str.startswith("C(month)")]
    rt.round(4).to_csv(RESULTS / "b_rating_model.csv", index=False)
    r = rt.query("term == 'ai10'").iloc[0]
    print(f"Rating: +0.1 AI score -> {r.coef:+.3f} stars "
          f"[{r.low:+.3f}, {r.high:+.3f}], p = {r.p_value:.3g}")

    # ---- within-reviewer before vs after ChatGPT ----------------------------
    both = df[df["user_both_periods"] == 1]
    cols = ["n_words", "root_ttr", "ai_score", "rating"]
    per_user = both.groupby(["user_id", "post_chatgpt"])[cols].mean().unstack()
    rows = []
    for c in cols:
        pre, post = per_user[(c, 0)], per_user[(c, 1)]
        ok = pre.notna() & post.notna()
        diff = post[ok] - pre[ok]
        try:
            p = stats.wilcoxon(diff).pvalue if ok.sum() > 10 else np.nan
        except ValueError:  # e.g. all differences are zero
            p = np.nan
        rows.append({"variable": c, "users": int(ok.sum()),
                     "mean_before": pre[ok].mean(), "mean_after": post[ok].mean(),
                     "mean_change": diff.mean(), "wilcoxon_p": p})
    within = pd.DataFrame(rows)
    within.round(4).to_csv(RESULTS / "b_within_reviewer.csv", index=False)
    print("\nWithin-reviewer (same users before vs after):\n" + within.round(4).to_string(index=False))

    # ---- monthly share of high-AI reviews (weighted) -------------------------
    m = (df.assign(w=df["sample_weight"], wf=df["sample_weight"] * df["ai_flag"])
           .groupby("month")[["w", "wf"]].sum())
    monthly = pd.DataFrame({"share_ai_flag": m["wf"] / m["w"],
                            "n_scored": df.groupby("month").size()})
    monthly.round(4).to_csv(RESULTS / "b_monthly_ai.csv")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(pd.to_datetime(monthly.index), monthly["share_ai_flag"] * 100, marker="o")
    ax.axvline(pd.Timestamp(CHATGPT_DATE), color="grey", linestyle="--")
    ax.text(pd.Timestamp(CHATGPT_DATE), ax.get_ylim()[1] * 0.95, " ChatGPT",
            color="grey", va="top")
    ax.set(title="Share of reviews with AI score >= 0.5 (weighted, 30+ words)",
           ylabel="% of reviews", xlabel="")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_b_monthly_ai.png", dpi=150)
    plt.close(fig)

    pp = df.groupby("post_chatgpt")[["ai_flag", "verified", "has_photo"]].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(pp.columns))
    ax.bar(x - 0.2, pp.loc[0], width=0.4, label="Before ChatGPT")
    ax.bar(x + 0.2, pp.loc[1], width=0.4, label="After ChatGPT")
    ax.set_xticks(x, ["AI score >= 0.5", "Verified purchase", "Has photo"])
    ax.set(ylabel="% of reviews", title="Before vs after ChatGPT (30+ word reviews)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_b_pre_post.png", dpi=150)
    plt.close(fig)

    (RESULTS / "b_analysis_log.json").write_text(json.dumps({
        "n_reviews": int(len(df)),
        "n_users_both_periods": int(both["user_id"].nunique()),
        "sensitivity_end": SENSITIVITY_END,
    }, indent=2))
    print(f"\nTables and figures saved to {RESULTS}")


if __name__ == "__main__":
    main()
