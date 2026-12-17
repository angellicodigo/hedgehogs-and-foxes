"""
Load the master dataset and build the final analysis dataset.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import pivot_index
from scripts import process_dataset


def init_dataset(
    path: Path | str = "data/master.parquet",
    min_year: int = 2021,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Loads `master.parquet`, unit-normalizes abstract embeddings, and filters papers by minimum year.

    Args:
        path: Path to the `master.parquet` file created by `generate_dataset`.
        min_year: Earliest submission year to keep in `papers`.

    Returns:
        Tuple `(papers, embeddings)` where `papers` is the metadata DataFrame (index aligned with
        embedding rows) and `embeddings` is an `(N, 768)` unit-normalized float64 array.
    """
    master = pd.read_parquet(path)
    embeddings = np.stack(master["embedding"]).astype(np.float64)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    papers = master.drop(columns="embedding")
    papers = papers[papers["year"] >= min_year]
    return papers, embeddings


def load_dataset(
    path: Path | str = "data/master.parquet",
    measures: Sequence[str] = ("pivot", "pivot_all"),
    min_year: int = 2021,
    k: int = 4,
    drop_chains: bool = True,
    similarity_threshold: float = 0.90,
) -> pd.DataFrame:
    """
    Builds the final `decided` analysis DataFrame of accepted/rejected papers with PI pivot measures.

    Args:
        path: Path to `master.parquet`.
        measures: Column names in PI measures to standardize into `*_z` columns.
        min_year: Earliest submission year to include.
        k: Minimum prior papers required and number of closest prior papers used for `pivot`.
        drop_chains: If True, excludes all papers belonging to any resubmission chain.
        similarity_threshold: Cosine similarity cutoff for detecting resubmission chains.

    Returns:
        DataFrame with one row per decided paper (`n_prior >= k`), including `accepted`,
        `log_n_prior`, `pi_papers`, `pivot`, and standardized `*_z` columns.
    """
    papers, embeddings = init_dataset(path=path, min_year=min_year)
    author_papers = process_dataset.build_author_papers(
        papers,
        embeddings,
        drop_chains=drop_chains,
        similarity_threshold=similarity_threshold,
    )
    pi_measures = pivot_index.compute_pi_measures(author_papers, embeddings, k_closest=k)

    outcomes = papers[["decision_group", "accepted", "n_authors"]]
    sample = pi_measures.merge(outcomes, left_on="paper_idx", right_index=True)
    sample = sample[sample["n_prior"] >= k].copy()

    sample["accepted"] = sample["accepted"].astype(int)
    sample["log_n_prior"] = np.log(sample["n_prior"])

    decided = sample[sample["decision_group"].isin(["accept", "reject"])].copy()
    decided["pi_papers"] = decided.groupby("pi_id")["pi_id"].transform("size")

    for column in measures:
        decided[f"{column}_z"] = (decided[column] - decided[column].mean()) / decided[column].std()

    return decided
