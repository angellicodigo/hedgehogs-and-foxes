"""
Dataset loading, resubmission-chain detection, and author-history construction.
"""

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def split_list(raw: str) -> list[str]:
    """
    Splits a comma-separated string of author names or IDs into trimmed non-empty items.

    Args:
        raw: Comma-separated string (or non-string/NaN).

    Returns:
        List of trimmed, non-empty strings in their original order.
    """
    if not isinstance(raw, str):
        return []
    items = [item.strip() for item in raw.split(",")]
    return [item for item in items if item]


def find_resubmission_chains(
    papers: pd.DataFrame,
    embeddings: np.ndarray,
    similarity_threshold: float = 0.90,
) -> pd.Series:
    """
    Groups papers from different years that share an author and have high abstract similarity into chains.

    Args:
        papers: DataFrame of papers indexed by `paper_idx`, containing `author_ids` and `year`.
        embeddings: 2D array of unit-normalized paper embeddings aligned with `papers.index`.
        similarity_threshold: Minimum cosine similarity required to link two papers as resubmissions.

    Returns:
        Series aligned with `papers.index` mapping each paper to an integer `chain` component ID.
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

    n_rows = len(embeddings)
    if linked_pairs:
        pairs = np.array(sorted(linked_pairs))
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n_rows, n_rows))
        _, chain_of_row = connected_components(graph, directed=False)
    else:
        chain_of_row = np.arange(n_rows)

    return pd.Series(chain_of_row[papers.index], index=papers.index, name="chain")


def build_author_papers(
    papers: pd.DataFrame,
    embeddings: np.ndarray | None = None,
    drop_chains: bool = False,
    similarity_threshold: float = 0.90,
) -> pd.DataFrame:
    """
    Expands papers into one row per `(paper_idx, author_id)` pair with a PI (last-author) indicator.

    Args:
        papers: DataFrame of papers indexed by `paper_idx`, containing `author_ids` and `year`.
        embeddings: 2D array of unit-normalized paper embeddings (required when `drop_chains=True`).
        drop_chains: If True, excludes all papers belonging to any resubmission chain.
        similarity_threshold: Minimum cosine similarity used to detect resubmission chains when `drop_chains=True`.

    Returns:
        DataFrame with columns `paper_idx`, `year`, `author_id`, and `is_pi`.
    """
    if drop_chains:
        if embeddings is None:
            raise ValueError("embeddings must be provided when drop_chains=True.")
        chain = find_resubmission_chains(papers, embeddings, similarity_threshold=similarity_threshold)
        drop = set(papers.index[chain.duplicated(keep=False)])
    else:
        drop = set()

    records = []
    for paper_idx, row in papers.iterrows():
        if paper_idx in drop:
            continue
        author_ids = list(dict.fromkeys(split_list(row["author_ids"])))
        pi_id = split_list(row["author_ids"])[-1]
        for author_id in author_ids:
            records.append(
                {
                    "paper_idx": paper_idx,
                    "year": row["year"],
                    "author_id": author_id,
                    "is_pi": author_id == pi_id,
                }
            )
    return pd.DataFrame(records)
