"""
Pivot index and PI specialization measure calculations.
"""

import numpy as np
import pandas as pd


def cosine_distance_to_mean(paper: np.ndarray, prior: np.ndarray) -> float:
    """
    Computes 1 minus the cosine similarity between a paper and the mean of prior papers.

    Args:
        paper: 1D unit-normalized embedding vector of the focal paper.
        prior: 2D array of unit-normalized embedding vectors of prior papers.

    Returns:
        Cosine distance (1 - cosine similarity) between `paper` and the normalized centroid of `prior`.
    """
    centroid = prior.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    return 1.0 - paper @ centroid


def cosine_distance_to_closest(paper: np.ndarray, prior: np.ndarray, k: int) -> float:
    """
    Computes 1 minus the cosine similarity between a paper and the mean of its `k` most similar prior papers.

    Args:
        paper: 1D unit-normalized embedding vector of the focal paper.
        prior: 2D array of unit-normalized embedding vectors of prior papers (at least `k` rows).
        k: Number of most similar prior papers to include in the reference centroid.

    Returns:
        Cosine distance (1 - cosine similarity) to the normalized mean of the `k` closest prior papers.
    """
    closest = np.argsort(prior @ paper)[::-1][:k]
    return cosine_distance_to_mean(paper, prior[closest])


def compute_pi_measures(
    author_papers: pd.DataFrame,
    embeddings: np.ndarray,
    k_closest: int = 4,
) -> pd.DataFrame:
    """
    Computes paper-level pivot measures from the perspective of each paper's PI (last author).

    Args:
        author_papers: DataFrame with columns `paper_idx`, `year`, `author_id`, and `is_pi`.
        embeddings: 2D array of unit-normalized paper embeddings indexed by `paper_idx`.
        k_closest: Minimum number of prior papers required and number of closest prior papers used for `pivot`.

    Returns:
        DataFrame with one row per PI paper (`paper_idx`, `pi_id`, `year`, `n_prior`, `pivot`, `pivot_all`),
        with `NaN` measures when `n_prior < k_closest`.
    """
    records = []

    for author_id, group in author_papers.groupby("author_id"):
        if not group["is_pi"].any():
            continue

        paper_indices = group["paper_idx"].to_numpy()
        years = group["year"].to_numpy()
        pi_papers = group[group["is_pi"]]

        for paper_idx, year in zip(pi_papers["paper_idx"], pi_papers["year"]):
            is_prior = years < year
            prior = embeddings[paper_indices[is_prior]]
            paper = embeddings[paper_idx]

            record = {
                "paper_idx": paper_idx,
                "pi_id": author_id,
                "year": year,
                "n_prior": len(prior),
                "pivot": np.nan,
                "pivot_all": np.nan,
            }

            if len(prior) >= k_closest:
                record["pivot"] = cosine_distance_to_closest(paper, prior, k_closest)
                record["pivot_all"] = cosine_distance_to_mean(paper, prior)

            records.append(record)

    return pd.DataFrame(records)
