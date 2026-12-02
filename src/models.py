"""Shared model helpers for sub-problem B (b03 and b04)."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

CONTROLS = ("log_words + rating + rating_extremity + verified + has_photo"
            " + title_words + log_rating_number")


def nb_fit(formula, df):
    """Negative binomial (NB2), product-clustered SEs, with a convergence check.

    Start values come from a Poisson fit. Methods are tried in turn until
    one converges with a sensible dispersion (alpha > 1e-3): the first run
    showed BFGS can stop at alpha = 0, which turns the model into Poisson
    and understates the standard errors.
    """
    d = df.dropna(subset=["log_rating_number"]).copy()
    groups = pd.factorize(d["parent_asin"])[0]
    cov = {"cov_type": "cluster", "cov_kwds": {"groups": groups}}

    pois = smf.poisson(formula, data=d).fit(disp=0, maxiter=200)
    start = np.append(pois.params.values, 1.0)
    model = smf.negativebinomial(formula, data=d)

    last = None
    for method, maxiter in (("newton", 300), ("bfgs", 1000), ("nm", 20000)):
        try:
            res = model.fit(start_params=start, method=method, maxiter=maxiter,
                            disp=0, **cov)
        except Exception as e:  # numerical failure: try the next method
            last = e
            continue
        if method == "nm":  # polish Nelder-Mead's answer with BFGS
            res = model.fit(start_params=res.params.values, method="bfgs",
                            maxiter=1000, disp=0, **cov)
        ok = res.mle_retvals.get("converged", False) and res.params["alpha"] > 1e-3
        if ok:
            res.fit_method = method
            return res, len(d)
        last = res
    raise RuntimeError(f"no method converged (last: {last})")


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
        "method": getattr(res, "fit_method", ""),
    })
    return out[~out["term"].str.startswith("C(")]


def run_nb_specs(specs, out_csv):
    """Fit each named (formula, data) spec, print the ai10 IRR, save one CSV."""
    tables = []
    for name, (formula, data) in specs.items():
        try:
            res, n = nb_fit(formula, data)
        except Exception as e:  # report and keep going with the other models
            print(f"{name}: FAILED ({type(e).__name__}: {e})")
            continue
        tables.append(irr_table(res, name, n))
        row = tables[-1].query("term == 'ai10'").iloc[0]
        alpha = res.params["alpha"]
        print(f"{name}: IRR(ai +0.1) = {row.irr:.3f} [{row.irr_low:.3f}, "
              f"{row.irr_high:.3f}], p = {row.p_value:.3g}, n = {n:,}, "
              f"alpha = {alpha:.2f} ({res.fit_method})")
    if tables:
        pd.concat(tables).round(4).to_csv(out_csv, index=False)
    return tables


def within_reviewer(df, cols):
    """Per-user mean before vs after ChatGPT, Wilcoxon signed-rank test."""
    both = df[df["user_both_periods"] == 1]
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
    return pd.DataFrame(rows)
