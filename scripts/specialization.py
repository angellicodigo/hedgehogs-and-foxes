"""
Paper-level specialization measures for the PI of each paper.

Team decisions this module follows:
    * Only papers from 2021 on are used: earlier papers have no OpenReview author ids,
      so authors can only be matched by name and namesakes get merged.
      Every author (the PI included) is identified by their OpenReview id.
    * Every paper that belongs to a chain of resubmissions is dropped, so no version
      is chosen by its decision.

The PI of a paper is its last listed author. For a paper by PI `a` submitted in
year `t`, the PI's history H(a, t) is every paper in which `a` appears (in any
author position) from years strictly before `t`. Papers from the same year are
never part of the history.

Measures computed for each PI paper with at least k = 4 prior papers (inspired by Hill et al., 2025):
    pivot        1 - cos(paper, mean of the k = 4 prior papers most similar to it)
    pivot_all    1 - cos(paper, mean of all prior papers); a check

All embeddings are L2-normalised first, so a dot product is a cosine similarity.
"""

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_master(
    path: str = "../embeddings/master.parquet",
    min_year: int = 2021,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Loads the master dataframe made by data/generate.py.

    Output:
        papers: one row per paper from `min_year` on. The index is the paper's row in
                the embeddings (it is not reset), so embeddings[paper_idx] always works.
        embeddings: (36070, 768) array with unit-length rows, for every paper.
    """
    master = pd.read_parquet(path)
    embeddings = np.stack(master["embedding"]).astype(np.float64)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    papers = master.drop(columns="embedding")
    papers = papers[papers["year"] >= min_year]
    return papers, embeddings


def split_list(raw: str) -> list[str]:
    """Splits a comma-separated string (author names or ids) into trimmed items, order kept."""
    if not isinstance(raw, str):
        return []
    items = [item.strip() for item in raw.split(",")]
    return [item for item in items if item]


# ---------------------------------------------------------------------------
# Resubmissions
# ---------------------------------------------------------------------------
def find_resubmission_chains(
    papers: pd.DataFrame,
    embeddings: np.ndarray,
    similarity_threshold: float = 0.90,
) -> pd.Series:
    """
    Groups papers that are versions of the same submission.

    Two papers are linked when they share an author id, come from different years and
    have a cosine similarity of at least `similarity_threshold`. Linked pairs are
    joined into chains (A -> B -> C).

    Output:
        chain: Series aligned with `papers`; papers in the same chain share a value.
               A paper that is not part of any chain has a chain of its own.
    """
    papers_by_author = {}
    for paper_idx, raw_ids in zip(papers.index, papers["author_ids"]):
        for author_id in set(split_list(raw_ids)):
            papers_by_author.setdefault(author_id, []).append(paper_idx)

    year_of = papers["year"]
    linked_pairs = set()

    for indices in papers_by_author.values():
        if len(indices) < 2:
            continue
        indices = np.array(indices)
        similarity = embeddings[indices] @ embeddings[indices].T
        rows, cols = np.where(np.triu(similarity >= similarity_threshold, k=1))
        for r, c in zip(rows, cols):
            if year_of[indices[r]] != year_of[indices[c]]:
                linked_pairs.add((indices[r], indices[c]))

    n_rows = len(embeddings)   # graph over embedding rows, since the index is not reset
    if linked_pairs:
        pairs = np.array(sorted(linked_pairs))
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n_rows, n_rows))
        _, chain_of_row = connected_components(graph, directed=False)
    else:
        chain_of_row = np.arange(n_rows)

    return pd.Series(chain_of_row[papers.index], index=papers.index, name="chain")


def resubmissions_to_drop(papers: pd.DataFrame, chain: pd.Series) -> set:
    """Every paper that is part of a chain of resubmissions; all of them are left out."""
    chain_size = chain.map(chain.value_counts())
    return set(papers.index[chain_size > 1])


# ---------------------------------------------------------------------------
# Author histories
# ---------------------------------------------------------------------------
def build_author_papers(papers: pd.DataFrame, drop: set) -> pd.DataFrame:
    """
    One row per (paper, author id), with whether the author is the PI (last author).
    Papers in `drop` are left out, both as observations and from every history.
    """
    records = []
    for paper_idx, row in papers.iterrows():
        if paper_idx in drop:
            continue
        author_ids = list(dict.fromkeys(split_list(row["author_ids"])))
        pi_id = split_list(row["author_ids"])[-1]
        for author_id in author_ids:
            records.append({
                "paper_idx": paper_idx,
                "year": row["year"],
                "author_id": author_id,
                "is_pi": author_id == pi_id,
            })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------
def cosine_distance_to_mean(paper: np.ndarray, prior: np.ndarray) -> float:
    """1 - cosine similarity between a paper and the mean of prior papers."""
    centroid = prior.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    return 1.0 - paper @ centroid


def cosine_distance_to_closest(paper: np.ndarray, prior: np.ndarray, k: int) -> float:
    """
    1 - cosine similarity between a paper and the mean of its k most similar prior papers.

    Why the k closest instead of all prior papers: a PI who works on two distant topics has a
    mean that sits between them, so a paper squarely in one of their topics would still look like
    a pivot. Callers only use it when there are at least k prior papers.
    """
    closest = np.argsort(prior @ paper)[::-1][:k]
    return cosine_distance_to_mean(paper, prior[closest])


def closest_pivots(author_papers: pd.DataFrame, embeddings: np.ndarray, ks: list[int]) -> pd.DataFrame:
    """
    The pivot for several values of k at once (one row per PI paper), for checking the choice of k.
    Column pivot_k{k} is NaN when the PI has fewer than k prior papers.
    """
    records = []
    for author_id, group in author_papers.groupby("author_id"):
        if not group["is_pi"].any():
            continue
        paper_indices = group["paper_idx"].to_numpy()
        years = group["year"].to_numpy()
        pi_papers = group[group["is_pi"]]
        for paper_idx, year in zip(pi_papers["paper_idx"], pi_papers["year"]):
            prior = embeddings[paper_indices[years < year]]
            record = {"paper_idx": paper_idx, "pi_id": author_id, "year": year, "n_prior": len(prior)}
            for k in ks:
                record[f"pivot_k{k}"] = cosine_distance_to_closest(embeddings[paper_idx], prior, k) if len(prior) >= k else np.nan
            records.append(record)
    return pd.DataFrame(records)


def compute_pi_measures(
    author_papers: pd.DataFrame,
    embeddings: np.ndarray,
    k_closest: int = 4,
) -> pd.DataFrame:
    """
    Computes the specialization measures for every paper, from the point of view of its PI.

    Output: one row per PI paper with
        paper_idx, pi_id, year, n_prior, pivot, pivot_all.
    Measures are NaN when the PI has fewer than k_closest prior papers, so every pivot
    is built from exactly k_closest papers.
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
