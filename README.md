# Foxes and Hedgehogs: Is research specialization predictive of ICLR acceptance?

Rohan Sykora, Emily You, Martin Zuniga, Angel Li, Yusuf Abdelnur (COS 424, Fall 2026)

We ask whether a paper that departs from its principal investigator's (PI's) earlier work is less likely to be accepted at ICLR. Each paper is embedded with SBERT. Its **pivot index** is how far it sits from the PI's most similar prior papers. We then relate the pivot index to acceptance, comparing each PI's papers with their own other papers.

**The main result is in [pivot_index.ipynb](pivot_index.ipynb).** The sections below explain how to set up the environment, rebuild the data and run the notebooks in order.

---

## 1. Set up the environment

```bash
conda env create -f environment.yml
conda activate iclr
```

On Princeton's Adroit cluster, run `ml purge && ml anaconda3/2026.7` first. If `environment.yml` changes, run `conda env update -f environment.yml --prune`.

Run every notebook and script **from the repository root** so that `from scripts import ...` and the `data/` paths resolve.

---

## 2. Data

### Source

Our data is the ICLR OpenReview dataset of González-Márquez and Kobak (2024). The original release covers ICLR 2017–2024 (`data/iclr24v2.parquet`). We use their extended version with ICLR 2025 (`data/iclr25v2.parquet`). Each row is one submission with its year, title, abstract, authors, OpenReview author ids, decision, reviewer scores, keywords and labels.

ICLR 2026 is **not** included. Our pull (`data/iclr26v1.parquet`) came before decisions and author lists were public, so those 19,793 papers have no decision, scores or authors. `scripts/update_dataset.py` can fill them in from the OpenReview API, but it is slow because of rate limits.

### Build the master dataframe

Every analysis notebook loads one file, `master.parquet`: each paper with its SBERT embedding, PI and outcome. The embeddings and the master file are large, so they are kept **outside the repository** and are never committed:

```
parent_folder/
├── COS424_Project/        # this repo
└── embeddings/
    ├── embedding_abstracts_only_av.npy   # SBERT embeddings (step a)
    └── master.parquet                     # made by data/generate.py (step b)
```

**a. Compute the SBERT embeddings** (GPU recommended). The script embeds every abstract in `iclr25v2.parquet` except "Anonymous" papers with `sentence-transformers/all-mpnet-base-v2`, mean-pooling the tokens:

```bash
sbatch jobs/job.slurm      # on Adroit; edit the paths and e-mail in the script first
# or directly:
python scripts/iclr_analysis.py --output_path <out_dir> --autotokenizer_path <model_dir>
```

Before running, change the hard-coded path to `iclr25v2.parquet` at the bottom of `scripts/iclr_analysis.py` to your own. Then copy `<out_dir>/embeddings_sbert/embedding_abstracts_only_av.npy` into `../embeddings/`.

**b. Build `master.parquet`** (a few seconds):

```bash
python data/generate.py
```

This writes `../embeddings/master.parquet`: 36,070 papers from 2017–2025 with "Anonymous" papers removed. It adds the PI (last author) and their OpenReview id, team size, `decision_group` (accept / reject / withdrawn / desk_rejected), `accepted`, `mean_score` and the embedding. Row *i* of the embeddings is row *i* of the dataframe, and the script checks this.

`pivot_index.ipynb` looks for `../embeddings/master.parquet` and then `data/master.parquet`. The older notebooks (`dim_reduction`, `tsne_visualizations`, `convex_hull_DEFUNCT`) read `data/master.parquet` only, so copy or symlink the file there to run them.

---

### Main analysis ([pivot_index.ipynb](pivot_index.ipynb))

The pivot measures are computed in `scripts/specialization.py`. The notebook makes these design choices:

1. **Sample.** Papers from 2021 on, since earlier papers have no OpenReview author ids. The PI is the last author. A paper enters once its PI has at least **K = 4** papers in earlier years, in any author position. Only accepted and rejected papers are modelled: 7,777 papers from 1,910 PIs, from 2022–2025.
2. **Resubmissions.** Two papers are versions of one submission when they share an author, come from different years and have cosine similarity ≥ 0.90. Every paper in such a chain is dropped, so no version is chosen by its decision.
3. **Pivot index.** 1 − cosine similarity between the paper and the mean of the K = 4 prior papers most similar to it. Standardised, so effects are per 1 SD of pivot. As a check, `pivot_all` uses the mean of all prior papers.
4. **Models.** Linear probability models with standard errors clustered by PI:
   - M0: pivot + year dummies (compares papers across all PIs)
   - M1: + PI dummies (compares each PI's papers with their own other papers)
   - **M2 (main):** M1 + log prior papers + team size


### Main findings

Effects are per 1 SD of pivot, in percentage points (pp) of acceptance probability.

1. **Across papers**, high-pivot papers are accepted less often: −3.1 pp (M0, p < 0.001).
2. **Within PI** (M2, main model): −1.8 pp (p = 0.03). The conditional logit (odds ratio 0.93, p = 0.02) and the all-prior pivot (−1.6 pp, p = 0.04) agree.
3. **The penalty fades with ICLR history.** By terciles of prior papers: −2.6 pp for 4–6 prior papers, −4.1 pp for 7–12 and +1.7 pp (n.s.) for 13+. The joint test that all tiers share one slope gives p = 0.004. In the continuous version, the slope rises 3.6 pp per log unit of prior papers (p < 0.001).
4. **The tier result depends on K.** M2 is stable for K = 2–5 (−1.4 to −1.8 pp), but the tiers differ significantly only for K = 4 and 5.
5. **It is prior papers, not submission volume**, that moderates the penalty.
6. **Prediction is weak** (AUC ≤ 0.55). The pivot index describes acceptance but cannot forecast it.



