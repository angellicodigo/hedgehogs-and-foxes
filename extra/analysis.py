"""
Statistical modeling, sample construction, and evaluation helpers for the pivot index analysis.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import sparse, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from statsmodels.discrete.conditional_models import ConditionalLogit

from scripts import specialization as sp


def prepare_analysis_samples(
    papers: pd.DataFrame,
    measures: pd.DataFrame,
    k_closest: int = 4,
    measure_cols: Sequence[str] = ("pivot", "pivot_recent", "pivot_all"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Merges PI pivot measures with paper outcomes and standardizes measures on decided papers.

    Returns `(scored, decided)` where `scored` includes withdrawn/desk-rejected papers that have
    reviewer scores, and `decided` restricts to accept/reject decisions.
    """
    outcomes = papers[["decision_group", "accepted", "mean_score", "n_authors"]]
    sample = measures.merge(outcomes, left_on="paper_idx", right_index=True)
    sample = sample[sample["n_prior"] >= k_closest].copy()

    sample["accepted"] = sample["accepted"].astype(int)
    sample["log_n_prior"] = np.log(sample["n_prior"])
    sample["pi_year"] = sample["pi_id"] + "_" + sample["year"].astype(str)

    decided = sample[sample["decision_group"].isin(["accept", "reject"])].copy()
    decided["pi_papers"] = decided.groupby("pi_id")["pi_id"].transform("size")

    for column in measure_cols:
        mean = decided[column].mean()
        std = decided[column].std()
        decided[f"{column}_z"] = (decided[column] - mean) / std
        sample[f"{column}_z"] = (sample[column] - mean) / std

    scored = sample.dropna(subset=["mean_score"]).copy()
    return scored, decided


def compute_retention_table(
    papers: pd.DataFrame,
    measures: pd.DataFrame,
    minimums: Sequence[int] = tuple(range(1, 11)),
) -> pd.DataFrame:
    """Computes decided paper and PI retention across minimum prior-paper thresholds."""
    with_history = measures.merge(papers[["decision_group"]], left_on="paper_idx", right_index=True)
    with_history = with_history[
        with_history["decision_group"].isin(["accept", "reject"]) & (with_history["n_prior"] >= 1)
    ]

    retention = pd.DataFrame(
        {
            "decided papers": [(with_history["n_prior"] >= m).sum() for m in minimums],
            "PIs": [with_history.loc[with_history["n_prior"] >= m, "pi_id"].nunique() for m in minimums],
        },
        index=pd.Index(minimums, name="minimum prior papers"),
    )
    retention["share of papers"] = retention["decided papers"] / retention["decided papers"].iloc[0]
    retention["share of PIs"] = retention["PIs"] / retention["PIs"].iloc[0]
    return retention


def format_top_pi_pivot_examples(
    papers: pd.DataFrame,
    decided: pd.DataFrame,
    author_papers: pd.DataFrame,
    embeddings: np.ndarray,
    k_closest: int = 4,
    n_pis: int = 3,
) -> str:
    """Formats the lowest- and highest-pivot papers and their K closest prior matches for top PIs."""
    top_pis = decided["pi_id"].value_counts().index[:n_pis]
    lines = []

    for pi_id in top_pis:
        pi_papers = decided[decided["pi_id"] == pi_id]
        history = author_papers[author_papers["author_id"] == pi_id]
        pi_name = papers.loc[pi_papers["paper_idx"].iloc[0], "last_author"]
        lines.append(f"\n{pi_name} ({len(pi_papers)} decided papers)")

        extremes = [
            ("lowest", pi_papers.loc[pi_papers["pivot"].idxmin()]),
            ("highest", pi_papers.loc[pi_papers["pivot"].idxmax()]),
        ]
        for label, row in extremes:
            prior_idx = history.loc[history["year"] < row["year"], "paper_idx"].to_numpy()
            similarity = embeddings[prior_idx] @ embeddings[row["paper_idx"]]
            percentile = (decided["pivot"] < row["pivot"]).mean() * 100
            title = papers.loc[row["paper_idx"], "title"]
            lines.append(
                f"  {label} pivot {row['pivot']:.2f} ({percentile:.0f}th percentile), "
                f"{row['year']}, {row['decision_group']}: {title}"
            )
            for j in np.argsort(similarity)[::-1][:k_closest]:
                prior_title = papers.loc[prior_idx[j], "title"]
                prior_year = papers.loc[prior_idx[j], "year"]
                lines.append(f"      ({similarity[j]:.2f}) {prior_year}: {prior_title}")

    return "\n".join(lines)


def binned_acceptance_share(
    values: pd.Series,
    outcome: pd.Series,
    quantiles: int = 5,
    labels: Sequence[str] = ("Q1", "Q2", "Q3", "Q4", "Q5"),
) -> pd.DataFrame:
    """Computes acceptance share and 95% confidence interval per quantile bin of `values`."""
    bins = pd.qcut(values, q=quantiles, labels=list(labels))
    grouped = outcome.groupby(bins, observed=True)
    table = pd.DataFrame(
        {
            "x": values.groupby(bins, observed=True).mean(),
            "mean": grouped.mean(),
            "se": grouped.sem(),
        }
    )
    table["low"] = table["mean"] - 1.96 * table["se"]
    table["high"] = table["mean"] + 1.96 * table["se"]
    return table


def compute_between_within_shares(decided: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Computes binned acceptance shares across all papers and within repeat PIs."""
    repeat_pis = decided[decided.groupby("pi_id")["pi_id"].transform("size") > 1].copy()
    repeat_pis["pivot_within"] = repeat_pis["pivot"] - repeat_pis.groupby("pi_id")["pivot"].transform("mean")
    repeat_pis["accepted_within"] = (
        repeat_pis["accepted"]
        - repeat_pis.groupby("pi_id")["accepted"].transform("mean")
        + repeat_pis["accepted"].mean()
    )
    between = binned_acceptance_share(decided["pivot"], decided["accepted"])
    within = binned_acceptance_share(repeat_pis["pivot_within"], repeat_pis["accepted_within"])
    return between, within


def split_variance(data: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Splits total variance into total SD, within-PI SD, and within-PI share of variance."""
    rows = []
    for column in columns:
        within = data[column] - data.groupby("pi_id")[column].transform("mean")
        rows.append(
            {
                "measure": column,
                "total SD": data[column].std(),
                "within-PI SD": within.std(),
                "within share of variance": within.var() / data[column].var(),
            }
        )
    return pd.DataFrame(rows).set_index("measure")


def summarize_pi_volume_distribution(decided: pd.DataFrame) -> pd.DataFrame:
    """Summarizes the distribution of PIs and papers by PI submission volume."""
    volume_groups = pd.cut(
        decided.groupby("pi_id").size(),
        [0, 1, 2, 4, 9, np.inf],
        labels=["1", "2", "3–4", "5–9", "10+"],
    )
    return pd.DataFrame(
        {
            "share of PIs": volume_groups.value_counts(normalize=True, sort=False),
            "share of papers": decided.groupby(decided["pi_id"].map(volume_groups), observed=True).size()
            / len(decided),
        }
    ).rename_axis("decided papers per PI")


def _fit_within_pi(formula: str, data: pd.DataFrame, settings: dict):
    """Frisch-Waugh-Lovell demeaning fallback when dummy matrix SVD fails to converge."""
    y, X = patsy.dmatrices(formula.replace(" + C(pi_id)", ""), data, return_type="dataframe")
    pi = data.loc[X.index, "pi_id"]
    y = y - y.groupby(pi).transform("mean")
    X = X.drop(columns="Intercept")
    X = X - X.groupby(pi).transform("mean")
    updated_settings = {**settings, "cov_kwds": {"groups": pd.factorize(pi)[0], "use_correction": False}}
    return sm.OLS(y, X).fit(**updated_settings)


def fit_ols_clustered(formula: str, data: pd.DataFrame):
    """
    Fits OLS with standard errors clustered by PI (without small-sample dummy inflation).
    Drops single-paper PIs when PI fixed effects `C(pi_id)` are included.
    """
    if "C(pi_id)" in formula:
        data = data[data.groupby("pi_id")["pi_id"].transform("size") > 1]
    groups = pd.factorize(data["pi_id"])[0]
    settings = dict(cov_type="cluster", cov_kwds={"groups": groups, "use_correction": False}, use_t=True)
    try:
        return smf.ols(formula, data).fit(**settings)
    except np.linalg.LinAlgError:
        return _fit_within_pi(formula, data, settings)


def extract_term_table(fit, terms: Sequence[str]) -> pd.DataFrame:
    """Extracts coefficient, 95% CI, and p-value for the specified model terms."""
    ci = fit.conf_int()
    return pd.DataFrame(
        {
            "coefficient": fit.params[list(terms)],
            "ci_low": ci.loc[list(terms), 0],
            "ci_high": ci.loc[list(terms), 1],
            "p_value": fit.pvalues[list(terms)],
        }
    )


def build_coefficient_table(fits: dict, term: str) -> pd.DataFrame:
    """Builds a comparison table for a single term across multiple fitted models."""
    table = pd.concat([extract_term_table(fit, [term]).set_axis([name]) for name, fit in fits.items()])
    table["n_papers"] = [int(fit.nobs) for fit in fits.values()]
    return table.rename_axis("model")


def build_paired_coefficient_table(fits_and_terms: Sequence[tuple[str, object, str]]) -> pd.DataFrame:
    """Builds a comparison table when each model uses a different focal term name."""
    tables = [build_coefficient_table({name: fit}, term) for name, fit, term in fits_and_terms]
    return pd.concat(tables)


def fit_conditional_logit_pivot(decided: pd.DataFrame) -> tuple[float, float]:
    """Fits a PI-conditional fixed-effects logit and returns `(odds_ratio, p_value)` for `pivot_z`."""
    year_dummies = pd.get_dummies(decided["year"], prefix="year", drop_first=True).astype(float)
    logit_x = pd.concat([decided[["pivot_z", "log_n_prior", "n_authors"]], year_dummies], axis=1)
    logit_fit = ConditionalLogit(
        decided["accepted"].to_numpy(),
        logit_x.to_numpy(),
        groups=decided["pi_id"].to_numpy(),
    ).fit(disp=0)
    pivot_pos = list(logit_x.columns).index("pivot_z")
    return float(np.exp(logit_fit.params[pivot_pos])), float(logit_fit.pvalues[pivot_pos])


def assign_tercile_tiers(
    decided: pd.DataFrame,
    scored: pd.DataFrame,
    k_closest: int = 4,
) -> list[str]:
    """Assigns `prior_tier` (terciles of `n_prior`) and centered `log_n_prior_c` to both frames."""
    low, high = (int(q) for q in np.quantile(decided["n_prior"], [1 / 3, 2 / 3]))
    labels = [f"Short ({k_closest}–{low})", f"Medium ({low + 1}–{high})", f"Long ({high + 1}+)"]
    bins = [k_closest - 1, low, high, np.inf]
    median_log_prior = np.log(decided["n_prior"].median())

    for frame in (decided, scored):
        frame["prior_tier"] = pd.cut(frame["n_prior"], bins, labels=labels)
        frame["log_n_prior_c"] = frame["log_n_prior"] - median_log_prior
    return labels


def fit_tier_interaction(
    data: pd.DataFrame,
    outcome: str,
    tiers: Sequence[str],
    controls_rhs: str,
    measure: str = "pivot_z",
) -> tuple[object, pd.DataFrame, float]:
    """
    Fits M2 with `measure` slope varying by `prior_tier`, returning `(fit, table, joint_p)`.
    """
    tier_term = f"C(prior_tier, Treatment('{tiers[0]}'))"
    fit = fit_ols_clustered(f"{outcome} ~ {measure} * {tier_term} + {controls_rhs}", data)
    names = list(fit.params.index)

    def _contrast(terms: Sequence[str]) -> np.ndarray:
        row = np.zeros(len(names))
        row[[names.index(term) for term in terms]] = 1
        return row

    diff_terms = {label: f"{measure}:{tier_term}[T.{label}]" for label in tiers[1:]}
    rows = {tiers[0]: _contrast([measure])}
    rows.update({label: _contrast([measure, diff_terms[label]]) for label in tiers[1:]})
    rows.update({f"{label.split()[0]} − {tiers[0].split()[0]}": _contrast([diff_terms[label]]) for label in tiers[1:]})

    table = pd.DataFrame(index=list(rows), columns=["coefficient", "ci_low", "ci_high", "p_value"], dtype=float)
    for label, row in rows.items():
        test = fit.t_test(row)
        table.loc[label] = [float(test.effect[0]), *test.conf_int()[0], float(np.squeeze(test.pvalue))]

    joint_p = float(fit.f_test(np.vstack([_contrast([diff_terms[label]]) for label in tiers[1:]])).pvalue)
    return fit, table, joint_p


def compute_continuous_history_slopes(
    fit,
    n_prior_series: pd.Series,
    k_closest: int = 4,
    show_values: Sequence[int] = (4, 6, 9, 13, 20, 30),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluates the continuous `pivot_z` slope across `n_prior` values with 95% CIs."""
    names = list(fit.params.index)
    median_prior = n_prior_series.median()
    q95 = n_prior_series.quantile(0.95)
    grid = np.unique(np.r_[np.geomspace(k_closest, q95, 60), show_values])

    rows = []
    for n in grid:
        row = np.zeros(len(names))
        row[names.index("pivot_z")] = 1
        row[names.index("pivot_z:log_n_prior_c")] = np.log(n) - np.log(median_prior)
        test = fit.t_test(row)
        rows.append([float(test.effect[0]), *test.conf_int()[0]])

    slope = pd.DataFrame(np.array(rows) * 100, index=grid, columns=["slope", "ci_low", "ci_high"])
    plotted = slope[slope.index <= q95]
    summary = slope.loc[list(show_values)].rename_axis("prior papers")
    return plotted, summary


def fit_volume_interaction_comparison(decided: pd.DataFrame, controls_rhs: str) -> tuple[float, pd.DataFrame]:
    """Compares `pivot_z:log_pi_papers_c` alone and alongside `pivot_z:log_n_prior_c`."""
    data = decided.copy()
    median_pi_papers = data.groupby("pi_id").size().median()
    data["log_pi_papers_c"] = np.log(data["pi_papers"] / median_pi_papers)

    corr = float(data[["log_pi_papers_c", "log_n_prior_c"]].corr().iloc[0, 1])
    volume_fits = {
        "volume alone": fit_ols_clustered(f"accepted ~ pivot_z + pivot_z:log_pi_papers_c + {controls_rhs}", data),
        "volume and prior papers": fit_ols_clustered(
            f"accepted ~ pivot_z + pivot_z:log_pi_papers_c + pivot_z:log_n_prior_c + {controls_rhs}",
            data,
        ),
    }
    terms = ["pivot_z", "pivot_z:log_pi_papers_c", "pivot_z:log_n_prior_c"]
    table = pd.concat(
        {name: extract_term_table(fit, [t for t in terms if t in fit.params]) for name, fit in volume_fits.items()}
    )
    return corr, table


def compute_pi_own_slope(group: pd.DataFrame) -> float:
    """Computes the unadjusted linear slope of `accepted` on `pivot_z` within one PI group."""
    centred = group["pivot_z"] - group["pivot_z"].mean()
    return float((centred * group["accepted"]).sum() / (centred ** 2).sum())


def select_qualifying_pis_for_tier_comparison(
    decided: pd.DataFrame,
    tiers: Sequence[str],
    min_papers: int = 5,
    n_examples: int = 3,
) -> tuple[pd.Index, pd.Index]:
    """Finds PIs with both outcomes and >= `min_papers` in both Short and Long tiers."""
    low, high = tiers[0], tiers[-1]
    per_tier = decided.groupby(["pi_id", "prior_tier"], observed=True).agg(
        papers=("accepted", "size"),
        accepted=("accepted", "sum"),
    )
    mixed = per_tier[
        (per_tier["papers"] >= min_papers) & (per_tier["accepted"] > 0) & (per_tier["accepted"] < per_tier["papers"])
    ]
    pivoted = mixed.reset_index().pivot(index="pi_id", columns="prior_tier", values="papers")
    in_both = pivoted.dropna(subset=[low, high])
    examples = in_both.sum(axis=1).sort_values(ascending=False).index[:n_examples]
    return in_both.index, examples


def compute_tier_gaps_and_slopes(
    decided: pd.DataFrame,
    qualifying_pis: pd.Index,
    tiers: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, int, float]:
    """Computes within-PI accepted-minus-rejected pivot gaps and Short-vs-Long slope sign test."""
    low, high = tiers[0], tiers[-1]

    def _pivot_gap(group: pd.DataFrame) -> float:
        return float(group.loc[group["accepted"] == 1, "pivot_z"].mean() - group.loc[group["accepted"] == 0, "pivot_z"].mean())

    gaps = (
        decided.groupby(["prior_tier", "pi_id"], observed=True)
        .filter(lambda g: 0 < g["accepted"].sum() < len(g))
        .groupby(["prior_tier", "pi_id"], observed=True)
        .apply(_pivot_gap, include_groups=False)
        .rename("gap")
        .reset_index()
    )
    gap_table = gaps.groupby("prior_tier", observed=True)["gap"].agg(["mean", "sem", "size"])

    slopes = (
        decided[decided["pi_id"].isin(qualifying_pis) & decided["prior_tier"].isin([low, high])]
        .groupby(["pi_id", "prior_tier"], observed=True)
        .apply(compute_pi_own_slope, include_groups=False)
        .unstack()
    )
    steeper_low = int((slopes[low] < slopes[high]).sum())
    sign_p = float(stats.binomtest(steeper_low, len(slopes)).pvalue)
    return gap_table, slopes, steeper_low, sign_p


def run_measure_suite(
    decided: pd.DataFrame,
    measure: str,
    tiers: Sequence[str],
    controls_rhs: str,
) -> pd.DataFrame:
    """Refits M0, M1, M2, tier interaction, and continuous interaction for a given pivot measure."""
    fits = {
        "M0: year dummies": fit_ols_clustered(f"accepted ~ {measure} + C(year)", decided),
        "M1: within-PI + year": fit_ols_clustered(f"accepted ~ {measure} + C(pi_id) + C(year)", decided),
        "M2: M1 with controls": fit_ols_clustered(f"accepted ~ {measure} + {controls_rhs}", decided),
    }
    rows = {name: (fit.params[measure], fit.pvalues[measure]) for name, fit in fits.items()}

    _, tier_table, joint_p = fit_tier_interaction(decided, "accepted", tiers, controls_rhs, measure)
    for tier in tiers:
        rows[f"M2 × tier, slope in {tier}"] = tuple(tier_table.loc[tier, ["coefficient", "p_value"]])
    rows["M2 × tier, all tiers equal (joint test)"] = (np.nan, joint_p)

    term = f"{measure}:log_n_prior_c"
    smooth = fit_ols_clustered(f"accepted ~ {measure} + {term} + {controls_rhs}", decided)
    rows["M2 × log prior papers, interaction"] = (smooth.params[term], smooth.pvalues[term])
    return pd.DataFrame(rows, index=["coefficient", "p_value"]).T


def _build_prediction_design_matrix(
    data: pd.DataFrame,
    features: Sequence[str],
    train_pis: pd.Index,
    use_pi: bool,
) -> sparse.csr_matrix:
    """Builds sparse design matrix of PI indicators and optional continuous features."""
    blocks = []
    if use_pi:
        pi_codes = pd.Categorical(data["pi_id"], categories=train_pis).codes
        blocks.append(
            sparse.csr_matrix(
                (np.ones(len(data)), (np.arange(len(data)), pi_codes)),
                shape=(len(data), len(train_pis)),
            )
        )
    if features:
        blocks.append(sparse.csr_matrix(data[list(features)].to_numpy(dtype=float)))
    return sparse.hstack(blocks).tocsr()


def evaluate_oos_prediction(
    decided: pd.DataFrame,
    train_max_year: int = 2024,
    test_year: int = 2025,
) -> tuple[pd.DataFrame, int, int]:
    """Evaluates L2-regularized logistic regression AUC predicting `test_year` acceptance."""
    train = decided[decided["year"] <= train_max_year]
    test = decided[(decided["year"] == test_year) & decided["pi_id"].isin(train["pi_id"])]
    train_pis = pd.Categorical(train["pi_id"]).categories

    feature_sets = {
        "pivot only": (["pivot_z"], False),
        "PI only": ([], True),
        "PI + pivot": (["pivot_z"], True),
        "PI + pivot + controls": (["pivot_z", "log_n_prior", "n_authors"], True),
    }

    rows = []
    for name, (features, use_pi) in feature_sets.items():
        model = LogisticRegression(C=0.3, max_iter=3000)
        model.fit(_build_prediction_design_matrix(train, features, train_pis, use_pi), train["accepted"])
        predicted = model.predict_proba(_build_prediction_design_matrix(test, features, train_pis, use_pi))[:, 1]
        rows.append({"features": name, "AUC": roc_auc_score(test["accepted"], predicted)})

    return pd.DataFrame(rows).set_index("features"), len(train), len(test)


def run_k_sensitivity_grid(
    papers: pd.DataFrame,
    author_papers: pd.DataFrame,
    embeddings: np.ndarray,
    controls_rhs: str,
    k_grid: Sequence[int] = (2, 3, 4, 5),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Runs the K sensitivity check across `k_grid`, returning `(spearman_corr, tiers_df, summary_df, n_common)`."""
    grid_pivots = sp.closest_pivots(author_papers, embeddings, list(k_grid))
    grid_base = grid_pivots.merge(
        papers[["decision_group", "accepted", "n_authors"]],
        left_on="paper_idx",
        right_index=True,
    )
    grid_base = grid_base[grid_base["decision_group"].isin(["accept", "reject"])].copy()
    grid_base["accepted"] = grid_base["accepted"].astype(int)
    n_with_history = int((grid_base["n_prior"] >= 1).sum())

    max_k = max(k_grid)
    common_mask = grid_base["n_prior"] >= max_k
    n_common = int(common_mask.sum())
    spearman_corr = grid_base.loc[common_mask, [f"pivot_k{k}" for k in k_grid]].corr("spearman")

    grid_rows, grid_tiers = [], []
    for k in k_grid:
        data = grid_base[grid_base["n_prior"] >= k].copy()
        column = f"pivot_k{k}"
        data["pivot_z"] = (data[column] - data[column].mean()) / data[column].std()
        data["log_n_prior"] = np.log(data["n_prior"])

        low, high = (int(q) for q in np.quantile(data["n_prior"], [1 / 3, 2 / 3]))
        labels = [f"Short ({k}–{low})", f"Medium ({low + 1}–{high})", f"Long ({high + 1}+)"]
        data["prior_tier"] = pd.cut(data["n_prior"], [k - 1, low, high, np.inf], labels=labels)

        m2 = fit_ols_clustered(f"accepted ~ pivot_z + {controls_rhs}", data)
        _, tiers, joint_p = fit_tier_interaction(data, "accepted", labels, controls_rhs)

        grid_rows.append(
            {
                "K": k,
                "decided papers": len(data),
                "share of papers": len(data) / n_with_history,
                "PIs": data["pi_id"].nunique(),
                "M2 (pp per SD)": m2.params["pivot_z"] * 100,
                "M2 p": m2.pvalues["pivot_z"],
                "tiers": " / ".join(label.split()[1].strip("()") for label in labels),
                "all tiers equal, p": joint_p,
            }
        )
        grid_tiers.extend(
            [
                {
                    "K": k,
                    "tier": label.split()[0],
                    "papers": int((data["prior_tier"] == label).sum()),
                    "slope (pp per SD)": tiers.loc[label, "coefficient"] * 100,
                    "p": tiers.loc[label, "p_value"],
                }
                for label in labels
            ]
        )

    return (
        spearman_corr,
        pd.DataFrame(grid_tiers).set_index(["K", "tier"]),
        pd.DataFrame(grid_rows).set_index("K"),
        n_common,
    )
