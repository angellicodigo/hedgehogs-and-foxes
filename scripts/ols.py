"""
OLS and within-PI linear probability models with PI-clustered standard errors.
"""

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf


def fit_within_pi(formula: str, data: pd.DataFrame, settings: dict):
    """
    Fits an OLS model after demeaning outcome and regressors within each PI (Frisch-Waugh-Lovell).

    Args:
        formula: Patsy/statsmodels regression formula (may include `+ C(pi_id)`).
        data: Analysis DataFrame containing `pi_id` and all variables in `formula`.
        settings: Keyword arguments passed to `sm.OLS(...).fit(...)` (e.g., clustered covariance settings).

    Returns:
        Fitted `statsmodels` OLS regression result object.
    """
    y, X = patsy.dmatrices(formula.replace(" + C(pi_id)", ""), data, return_type="dataframe")
    pi = data.loc[X.index, "pi_id"]
    y = y - y.groupby(pi).transform("mean")
    X = X.drop(columns="Intercept")
    X = X - X.groupby(pi).transform("mean")
    settings = {**settings, "cov_kwds": {"groups": pd.factorize(pi)[0], "use_correction": False}}
    return sm.OLS(y, X).fit(**settings)


def fit_ols(formula: str, data: pd.DataFrame):
    """
    Fits an OLS linear probability model with standard errors clustered by PI.

    Args:
        formula: Patsy/statsmodels regression formula.
        data: Analysis DataFrame containing `pi_id` and all variables in `formula`.

    Returns:
        Fitted `statsmodels` regression result object (falling back to `fit_within_pi` if SVD fails).
    """
    if "C(pi_id)" in formula:
        # Many PIs have a single decided paper. Their own dummy fits that paper exactly, so it says
        # nothing about pivot. Use within-PI demeaning directly to avoid a large dense dummy SVD.
        data = data[data.groupby("pi_id")["pi_id"].transform("size") > 1]
        groups = pd.factorize(data["pi_id"])[0]
        settings = dict(cov_type="cluster", cov_kwds={"groups": groups, "use_correction": False}, use_t=True)
        return fit_within_pi(formula, data, settings)
    groups = pd.factorize(data["pi_id"])[0]
    settings = dict(cov_type="cluster", cov_kwds={"groups": groups, "use_correction": False}, use_t=True)
    return smf.ols(formula, data).fit(**settings)


def term_table(fit, terms: list[str]) -> pd.DataFrame:
    """
    Extracts coefficients, 95% confidence intervals, and p-values for selected regression terms.

    Args:
        fit: Fitted `statsmodels` regression result object.
        terms: List of parameter names to extract from `fit`.

    Returns:
        DataFrame indexed by `terms` with columns `coefficient`, `ci_low`, `ci_high`, and `p_value`.
    """
    ci = fit.conf_int()
    return pd.DataFrame({
        "coefficient": fit.params[terms],
        "ci_low": ci.loc[terms, 0],
        "ci_high": ci.loc[terms, 1],
        "p_value": fit.pvalues[terms],
    })


def coefficient_table(fits: dict, term: str) -> pd.DataFrame:
    """
    Combines estimates for a single term across multiple fitted models into one summary table.

    Args:
        fits: Mapping from model name to fitted `statsmodels` result object.
        term: Parameter name to extract from each model.

    Returns:
        DataFrame indexed by model name with `coefficient`, `ci_low`, `ci_high`, `p_value`, and `n_papers`.
    """
    table = pd.concat([term_table(fit, [term]).set_axis([name]) for name, fit in fits.items()])
    table["n_papers"] = [int(fit.nobs) for fit in fits.values()]
    return table.rename_axis("model")


def tercile_tiers(n_prior: pd.Series, minimum: int) -> tuple[list[str], list[float]]:
    """
    Computes three equal-sized prior-paper tiers (Short, Medium, Long) based on terciles of `n_prior`.

    Args:
        n_prior: Series of prior-paper counts per observation.
        minimum: Minimum prior-paper count included in the sample (e.g., `K = 4`).

    Returns:
        Tuple `(labels, bins)` where `labels` are the three tier names and `bins` are the `pd.cut` edges.
    """
    low, high = (int(q) for q in np.quantile(n_prior, [1 / 3, 2 / 3]))
    labels = [f"Short ({minimum}–{low})", f"Medium ({low + 1}–{high})", f"Long ({high + 1}+)"]
    return labels, [minimum - 1, low, high, np.inf]


def tier_interaction(
    data: pd.DataFrame,
    tiers: list[str],
    controls: str = "log_n_prior + n_authors + C(pi_id) + C(year)",
):
    """
    Fits the M2 model with `pivot_z` interacted with `prior_tier` and tests whether tier slopes differ.

    Args:
        data: Analysis DataFrame containing `accepted`, `pivot_z`, `prior_tier`, `pi_id`, and controls.
        tiers: Ordered list of tier labels (first label is used as the reference tier).
        controls: Right-hand-side control and fixed-effect formula terms.

    Returns:
        Tuple `(fit, table, joint_p)` with the fitted model, a DataFrame of within-tier slopes and
        differences from the reference tier, and the joint F-test p-value for equal slopes.
    """
    tier = f"C(prior_tier, Treatment('{tiers[0]}'))"
    fit = fit_ols(f"accepted ~ pivot_z * {tier} + {controls}", data)
    names = list(fit.params.index)

    def contrast(terms: list[str]) -> np.ndarray:
        row = np.zeros(len(names))
        row[[names.index(term) for term in terms]] = 1
        return row

    difference = {label: f"pivot_z:{tier}[T.{label}]" for label in tiers[1:]}
    rows = {tiers[0]: contrast(["pivot_z"])}
    rows.update({label: contrast(["pivot_z", difference[label]]) for label in tiers[1:]})
    rows.update({f"{label.split()[0]} − {tiers[0].split()[0]}": contrast([difference[label]]) for label in tiers[1:]})

    table = pd.DataFrame(index=list(rows), columns=["coefficient", "ci_low", "ci_high", "p_value"], dtype=float)
    for label, row in rows.items():
        test = fit.t_test(row)
        table.loc[label] = [float(test.effect[0]), *test.conf_int()[0], float(np.squeeze(test.pvalue))]
    joint_p = float(fit.f_test(np.vstack([contrast([difference[label]]) for label in tiers[1:]])).pvalue)
    return fit, table, joint_p


def stars(p: float) -> str:
    """
    Converts a p-value into standard significance-star notation.

    Args:
        p: Two-sided p-value.

    Returns:
        `'***'` (`p < 0.001`), `'**'` (`p < 0.01`), `'*'` (`p < 0.05`), or `''`.
    """
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def regression_table(fit, terms: list[str], labels: list[str] | None = None) -> pd.DataFrame:
    """
    Formats a regression summary table with coefficients, clustered standard errors, p-values, and stars.

    Args:
        fit: Fitted `statsmodels` regression result object.
        terms: List of parameter names to include.
        labels: Optional display names replacing `terms` as the DataFrame index.

    Returns:
        DataFrame with columns `coefficient`, `se`, `p_value`, and `sig`.
    """
    df = pd.DataFrame({
        "coefficient": fit.params[terms],
        "se": fit.bse[terms],
        "p_value": fit.pvalues[terms],
    })
    df["sig"] = [stars(p) for p in df["p_value"]]
    if labels is not None:
        df.index = labels
    return df


def format_table(df: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    """
    Rounds numeric columns for display while formatting tiny p-values in scientific notation instead of `0.0`.

    Args:
        df: Regression summary DataFrame containing a `p_value` column.
        decimals: Number of decimal places for non-p-value numeric columns.

    Returns:
        Formatted copy of `df` ready for display.
    """
    out = df.copy()
    numeric_cols = [c for c in out.select_dtypes(include="number").columns if c != "p_value"]
    out[numeric_cols] = out[numeric_cols].round(decimals)
    if "p_value" in out.columns:
        out["p_value"] = out["p_value"].map(lambda p: f"{p:.2e}" if p < 10 ** (-decimals) else f"{p:.{decimals}f}")
    return out
