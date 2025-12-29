
# src/pathways.py
from __future__ import annotations

from pathlib import Path
import pandas as pd

try:
    import gseapy as gp
except ImportError as e:
    raise ImportError(
        "Missing dependency: gseapy. Install with: pip install gseapy"
    ) from e


def _project_root() -> Path:
    # src/pathways.py
    return Path(__file__).resolve().parents[1]


def run_pathway_batch(
    expr_df: pd.DataFrame,
    gene_set: str | Path = "KEGG",
    batch_size: int = 200,
) -> pd.DataFrame:
    """
    Run ssGSEA on an expression matrix that already has mapped gene symbols.

    Input:  Samples x Genes (no labels ideally)
    Output: Samples x Pathways (NES scores)

    Notes:
    - Uses rank normalization (sample_norm_method="rank").
    - Uses scale=True.
    """
    if gene_set == "KEGG":
        gene_set = _project_root() / "data" / "pathways" / "kegg_2025.gmt"
    gene_set = Path(gene_set)

    if not gene_set.exists():
        raise FileNotFoundError(f"Gene set file not found: {gene_set}")

    # Drop obvious metadata if present
    expr = expr_df.drop(columns=["caseID", "cancer_type", "surv_class", "y"], errors="ignore")

    print("Expression matrix shape:", expr.shape)

    # Transpose for gseapy: genes = rows, samples = columns
    expr_t = expr.T
    expr_t.columns = expr_t.columns.astype(str)

    all_scores = []

    for i in range(0, expr_t.shape[1], batch_size):
        batch = expr_t.iloc[:, i : i + batch_size].astype(float)
        print(f"Running ssGSEA batch {i}-{i + batch.shape[1]} using {gene_set.name}")

        enr = gp.ssgsea(
            data=batch,
            gene_sets=str(gene_set),
            sample_norm_method="rank",
            scale=True,
            outdir=None,
            min_size=1,
            max_size=10000,
        )

        # Term x Sample -> pivot -> concatenate
        batch_scores = enr.res2d.pivot(index="Term", columns="Name", values="NES")
        all_scores.append(batch_scores)

    pathway_scores = pd.concat(all_scores, axis=1)

    # Back to Sample x Pathway
    pathway_scores = pathway_scores.T
    print("Final pathway matrix:", pathway_scores.shape)

    return pathway_scores
