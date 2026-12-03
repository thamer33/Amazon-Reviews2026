"""Sub-problem B, step 5: robustness to the choice of detector.

Re-estimates the main-sample results with a second, independent detector
(HC3 RoBERTa, trained on ChatGPT answers, no Amazon data) next to the
primary one (Fakespot RoBERTa, whose training data reportedly includes
Amazon Reviews 2023). If both detectors tell the same story, the findings
do not hinge on one detector or on training-data leakage.

Needs data/b_analysis.parquet (from b02, fakespot) and
results/scores/b_scores_hc3.parquet (from b01 --detector hc3).

Writes to results/:
  b_detector_agreement.json      correlation, flag agreement, Cohen's kappa
  b_monthly_ai_ci.csv            monthly AI-flag share, both detectors,
                                 bootstrap 95% CIs (1,000 resamples)
  fig_b_monthly_two_detectors.png
  b_robustness_models.csv        every model, both detectors, all terms
  b_robustness_summary.csv       ai10 effect side by side (one row per model)

Models (main sample, 30+ word reviews), as in b03:
  M1 base, M2 month FE, M4 until 2023-03, M8a verified only,
  M8b unverified only, and the rating OLS (H2).
The panel (H3) and the unverified booster were scored with Fakespot only.

Usage:
    python src/b05_robustness.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from config import CHATGPT_DATE, DATA, RESULTS, SEED
from io_utils import load_table
from models import CONTROLS, irr_table, nb_fit

SENSITIVITY_END = pd.Timestamp("2023-03-31") + pd.Timedelta(days=1)
DETECTORS = ("fakespot", "hc3")
N_BOOT = 1000


def with_detector(base, hc3, detector):
    """Copy of the analysis table with ai_score/ai_flag from one detector."""
    d = base.copy()
    if detector == "hc3":
        d = d.drop(columns=["ai_score"]).merge(hc3, on="review_id", how="inner")
    d["ai_flag"] = (d["ai_score"] >= 0.5).astype(int)
    d["ai10"] = d["ai_score"] * 10
    return d


def agreement(base, hc3):
    m = base[["review_id", "ai_score"]].merge(
        hc3.rename(columns={"ai_score": "hc3"}), on="review_id")
    f = (m["ai_score"] >= 0.5).astype(int)
    h = (m["hc3"] >= 0.5).astype(int)
    po = (f == h).mean()
    pe = f.mean() * h.mean() + (1 - f.mean()) * (1 - h.mean())
    return {
        "reviews_compared": int(len(m)),
        "pearson_r": float(m["ai_score"].corr(m["hc3"])),
        "spearman_rho": float(stats.spearmanr(m["ai_score"], m["hc3"])[0]),
        "share_flagged_fakespot": float(f.mean()),
        "share_flagged_hc3": float(h.mean()),
        "flag_agreement": float(po),
        "cohens_kappa": float((po - pe) / (1 - pe)) if pe < 1 else float("nan"),
        "both_flagged": int(((f == 1) & (h == 1)).sum()),
    }


def monthly_ci(d, detector, rng):
    """Share of AI-flagged reviews per month with a bootstrap 95% CI.

    The main sample is stratified by month, so within a month every review
    has the same weight and the share is a plain proportion.
    """
    rows = []
    for month, g in d.groupby("month"):
        x = g["ai_flag"].to_numpy()
        boots = rng.choice(x, size=(N_BOOT, len(x)), replace=True).mean(axis=1)
        rows.append({"month": month, "detector": detector, "share": x.mean(),
                     "low": np.percentile(boots, 2.5),
                     "high": np.percentile(boots, 97.5), "n": len(x)})
    return rows


def main():
    RESULTS.mkdir(exist_ok=True)
    base = load_table(DATA / "b_analysis.parquet")
    hc3 = load_table(RESULTS / "scores" / "b_scores_hc3.parquet")

    agree = agreement(base, hc3)
    (RESULTS / "b_detector_agreement.json").write_text(json.dumps(agree, indent=2))
    print("Detector agreement:\n" + json.dumps(agree, indent=2))

    rng = np.random.default_rng(SEED)
    monthly, model_tables, summary = [], [], []
    for det in DETECTORS:
        d = with_detector(base, hc3, det)
        monthly += monthly_ci(d, det, rng)

        no_verified = CONTROLS.replace(" + verified", "")
        specs = {
            "M1_base": (f"helpful_vote ~ ai10 + {CONTROLS} + log_age", d),
            "M2_month_fe": (f"helpful_vote ~ ai10 + {CONTROLS} + C(month)", d),
            "M4_until_2023_03": (f"helpful_vote ~ ai10 + {CONTROLS} + log_age",
                                 d[d["date"] < SENSITIVITY_END]),
            "M8a_verified_only": (f"helpful_vote ~ ai10 + {no_verified} + log_age",
                                  d[d["verified"] == 1]),
            "M8b_unverified_only": (f"helpful_vote ~ ai10 + {no_verified} + log_age",
                                    d[d["verified"] == 0]),
        }
        for name, (formula, data) in specs.items():
            try:
                res, n = nb_fit(formula, data)
            except Exception as e:  # report and keep going
                print(f"{det} {name}: FAILED ({type(e).__name__}: {e})")
                continue
            t = irr_table(res, name, n).assign(detector=det)
            model_tables.append(t)
            r = t.query("term == 'ai10'").iloc[0]
            summary.append({"detector": det, "model": name, "effect": "IRR per +0.1",
                            "estimate": r.irr, "low": r.irr_low, "high": r.irr_high,
                            "p_value": r.p_value, "n": n})
            print(f"{det} {name}: IRR = {r.irr:.3f} [{r.irr_low:.3f}, {r.irr_high:.3f}], "
                  f"p = {r.p_value:.3g}, n = {n:,}")

        dd = d.dropna(subset=["log_rating_number"])
        rating = smf.ols(
            "rating ~ ai10 + log_words + verified + has_photo + title_words"
            " + log_rating_number + C(month)", data=dd,
        ).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["parent_asin"])[0]})
        lo, hi = rating.conf_int().loc["ai10"]
        summary.append({"detector": det, "model": "H2_rating_ols", "effect": "stars per +0.1",
                        "estimate": rating.params["ai10"], "low": lo, "high": hi,
                        "p_value": rating.pvalues["ai10"], "n": int(rating.nobs)})
        print(f"{det} rating: {rating.params['ai10']:+.4f} stars [{lo:+.4f}, {hi:+.4f}], "
              f"p = {rating.pvalues['ai10']:.3g}")

        pre = d.loc[d["post_chatgpt"] == 0, "ai_flag"].mean()
        post = d.loc[d["post_chatgpt"] == 1, "ai_flag"].mean()
        summary.append({"detector": det, "model": "share_flagged_before", "effect": "share",
                        "estimate": pre, "low": np.nan, "high": np.nan, "p_value": np.nan,
                        "n": int((d["post_chatgpt"] == 0).sum())})
        summary.append({"detector": det, "model": "share_flagged_after", "effect": "share",
                        "estimate": post, "low": np.nan, "high": np.nan, "p_value": np.nan,
                        "n": int((d["post_chatgpt"] == 1).sum())})

    pd.DataFrame(monthly).round(5).to_csv(RESULTS / "b_monthly_ai_ci.csv", index=False)
    if model_tables:
        pd.concat(model_tables).round(4).to_csv(RESULTS / "b_robustness_models.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.round(4).to_csv(RESULTS / "b_robustness_summary.csv", index=False)
    print("\nSummary:\n" + summary.round(4).to_string(index=False))

    # ---- figure: monthly share, both detectors, with CIs --------------------
    mon = pd.DataFrame(monthly)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for det, colour in zip(DETECTORS, ("#2a6fdb", "#e07a1f")):
        s = mon[mon["detector"] == det]
        x = pd.to_datetime(s["month"])
        ax.plot(x, s["share"] * 100, marker="o", color=colour, label=det)
        ax.fill_between(x, s["low"] * 100, s["high"] * 100, color=colour, alpha=0.15)
    ax.axvline(pd.Timestamp(CHATGPT_DATE), color="grey", linestyle="--")
    ax.text(pd.Timestamp(CHATGPT_DATE), ax.get_ylim()[1] * 0.97, " ChatGPT",
            color="grey", va="top")
    ax.set(title="Share of reviews flagged as AI-written (30+ words), 95% bootstrap CI",
           ylabel="% of reviews")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_b_monthly_two_detectors.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
