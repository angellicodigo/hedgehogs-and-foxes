"""
Build the master paper dataset (master.parquet) from raw ICLR metadata and SBERT embeddings.
"""

import gc
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from scripts import embeddings


def download_autotokenizer(
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
    target_dir: Path | str | None = None,
) -> Path:
    """
    Downloads and caches a Hugging Face tokenizer and model locally (reusing cached files if present).

    Args:
        model_name: Hugging Face model identifier.
        target_dir: Local directory to save weights and tokenizer files.

    Returns:
        Resolved `Path` to the local model directory.
    """
    local_dir = Path(target_dir) if target_dir is not None else Path("autotokenizer") / model_name.split("/")[-1]

    if (local_dir / "config.json").exists():
        print(f"Autotokenizer already downloaded: {local_dir.resolve()}")
        return local_dir.resolve()

    local_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    tokenizer.save_pretrained(local_dir)
    model.save_pretrained(local_dir)

    return local_dir.resolve()


def generate_embeddings(
    abstracts: list[str] | None = None,
    model_path: str = "sentence-transformers/all-mpnet-base-v2",
    target_dir: Path | str = "data/embeddings_sbert",
    autotokenizer_path: Path | str | None = None,
    batch_size: int = 256,
    seed: int = 42,
) -> Path:
    """
    Generates and saves SBERT abstract embeddings (`cls`, `sep`, `av`) to `.npy` files if not already cached.

    Args:
        abstracts: List of paper abstract strings to encode when cached `.npy` files do not exist.
        model_path: Hugging Face model identifier used if `autotokenizer_path` is not provided.
        target_dir: Directory where `embedding_abstracts_only_{cls,sep,av}.npy` are stored.
        autotokenizer_path: Optional local directory containing pre-downloaded model weights/tokenizer.
        batch_size: Number of abstracts encoded per forward pass.
        seed: Random seed.

    Returns:
        Resolved `Path` to `target_dir` containing the saved `.npy` embedding files.
    """
    random.seed(seed)
    target_path = Path(target_dir)
    cls_file = target_path / "embedding_abstracts_only_cls.npy"
    sep_file = target_path / "embedding_abstracts_only_sep.npy"
    av_file = target_path / "embedding_abstracts_only_av.npy"

    if target_path.is_dir() and cls_file.exists() and sep_file.exists() and av_file.exists():
        print(f"Embeddings folder and files already exist: {target_path.resolve()}")
        return target_path.resolve()

    if abstracts is None:
        raise ValueError("Must provide 'abstracts' when embeddings do not already exist in 'target_dir'.")

    resolved_model_path = (
        Path(autotokenizer_path) if autotokenizer_path is not None else download_autotokenizer(model_name=model_path)
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Model: SBERT")
    print(f"Running on device: {device}")
    print(f"Loading weights from: {resolved_model_path}")

    tokenizer = AutoTokenizer.from_pretrained(str(resolved_model_path))
    model = AutoModel.from_pretrained(str(resolved_model_path)).to(device)

    embedding_cls, embedding_sep, embedding_av = embeddings.generate_embeddings(
        abstracts, tokenizer, model, device, batch_size=batch_size
    )

    target_path.mkdir(parents=True, exist_ok=True)
    np.save(cls_file, embedding_cls)
    np.save(sep_file, embedding_sep)
    np.save(av_file, embedding_av)
    print(f"Saved embeddings to: {target_path.resolve()}")

    model = None
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return target_path.resolve()


def _parse_comma_list(series: pd.Series) -> pd.Series:
    """
    Splits a Series of comma-separated strings into lists of trimmed non-empty strings.

    Args:
        series: String Series (e.g., `authors` or `author_ids`).

    Returns:
        Series of `list[str]` values aligned with `series`.
    """
    return series.fillna("").str.split(",").apply(lambda items: [s.strip() for s in items if s.strip()])


def _validate_embeddings(papers: pd.DataFrame, embedding_av: np.ndarray) -> None:
    """
    Checks that `embedding_av` matches `papers` row count and gives identical vectors for duplicate abstracts.

    Args:
        papers: Paper metadata DataFrame.
        embedding_av: 2D array of mean-pooled abstract embeddings.

    Returns:
        None (raises `ValueError` if validation fails).
    """
    if len(embedding_av) != len(papers):
        raise ValueError(
            f"Embedding row count ({len(embedding_av)}) does not match papers ({len(papers)})."
        )

    duplicates = papers[papers["abstract"].duplicated(keep=False)].groupby("abstract").groups
    for indices in duplicates.values():
        if not np.allclose(embedding_av[indices[0]], embedding_av[indices[1]]):
            raise ValueError("Duplicate abstracts have mismatched embeddings.")


def _classify_decisions(decisions: pd.Series) -> pd.Series:
    """
    Maps raw OpenReview decision strings into standardized outcome groups (`accept`, `reject`, `withdrawn`, `desk_rejected`, `other`).

    Args:
        decisions: Series of raw OpenReview `decision` strings.

    Returns:
        Series of standardized decision-group strings aligned with `decisions`.
    """
    values = np.select(
        [
            decisions.str.startswith("Accept"),
            decisions.isin(["Reject", "Invite to Workshop Track"]),
            decisions == "Withdrawn",
            decisions == "Desk rejected",
        ],
        ["accept", "reject", "withdrawn", "desk_rejected"],
        default="other",
    )
    return pd.Series(values, index=decisions.index)


def prepare_raw_papers(data_dir: Path | str = "data") -> pd.DataFrame:
    """
    Loads `iclr25v2.parquet`, drops anonymous submissions, and writes the 2021+ subset to disk.

    Args:
        data_dir: Directory containing `iclr25v2.parquet`.

    Returns:
        DataFrame of all non-anonymous papers with a reset 0-based index.
    """
    data_path = Path(data_dir)
    raw_papers = pd.read_parquet(data_path / "iclr25v2.parquet")
    papers = raw_papers[raw_papers["authors"] != "Anonymous"].reset_index(drop=True)

    papers[papers["year"] > 2020].to_parquet(
        data_path / "iclr25v2_no_anonymous.parquet",
        index=False,
    )
    return papers


def save_master_dataset(
    papers: pd.DataFrame,
    embedding_av: np.ndarray,
    output_path: Path | str = "data/master.parquet",
    overwrite: bool = False,
) -> Path:
    """
    Attaches derived author/decision columns and SBERT embeddings to `papers` and saves `master.parquet`.

    Args:
        papers: Non-anonymous paper metadata DataFrame.
        embedding_av: 2D array of mean-pooled abstract embeddings aligned with `papers`.
        output_path: Destination path for `master.parquet`.
        overwrite: If False and `output_path` exists, skips writing and returns `output_path`.

    Returns:
        `Path` to the saved `master.parquet` file.
    """
    master_path = Path(output_path)
    if master_path.exists() and not overwrite:
        return master_path

    _validate_embeddings(papers, embedding_av)

    master = papers.copy()
    master.insert(0, "paper_idx", master.index)

    authors = _parse_comma_list(master["authors"])
    author_ids = _parse_comma_list(master["author_ids"])

    master["n_authors"] = authors.str.len()
    master["last_author"] = authors.str[-1]
    master["last_author_id"] = author_ids.str[-1]
    master["has_author_ids"] = master["year"] > 2020
    master["decision_group"] = _classify_decisions(master["decision"])
    master["accepted"] = master["decision_group"] == "accept"
    master["mean_score"] = master["scores"].apply(lambda scores: np.mean(scores) if len(scores) > 0 else np.nan)
    master["embedding"] = list(embedding_av)

    master_path.parent.mkdir(parents=True, exist_ok=True)
    master.to_parquet(master_path, index=False)
    return master_path


def generate_dataset(
    embeddings_dir: Path | str = "data/embeddings_sbert",
    output_dir: Path | str = "data/master.parquet",
    data_dir: Path | str = "data",
    overwrite: bool = False,
) -> Path:
    """
    Builds `master.parquet` from raw ICLR metadata and precomputed SBERT embeddings if not already cached.

    Args:
        embeddings_dir: Directory containing `embedding_abstracts_only_av.npy`.
        output_dir: Destination path for `master.parquet`.
        data_dir: Directory containing `iclr25v2.parquet`.
        overwrite: If True, rebuilds `master.parquet` even if it already exists.

    Returns:
        Resolved `Path` to `master.parquet`.
    """
    master_path = Path(output_dir)
    if master_path.exists() and not overwrite:
        print(f"Master dataset already exists: {master_path.resolve()}")
        return master_path.resolve()

    papers = prepare_raw_papers(data_dir)
    embedding_av = np.load(Path(embeddings_dir) / "embedding_abstracts_only_av.npy")
    saved_path = save_master_dataset(papers, embedding_av, output_path=master_path, overwrite=overwrite)
    print(f"Master dataframe: {len(papers)} papers, {papers['year'].min()}-{papers['year'].max()}")
    print(f"Saved to {saved_path.resolve()}")
    return saved_path.resolve()
