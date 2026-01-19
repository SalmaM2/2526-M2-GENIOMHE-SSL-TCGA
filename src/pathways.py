# src/pathways.py
from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd

try:
    import gseapy as gp
except ImportError as e:
    raise ImportError(
        "Missing dependency: gseapy. Install with: pip install gseapy"
    ) from e


# --------------------------------------------------
# Utilities
# --------------------------------------------------
def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


# --------------------------------------------------
# Core logic (UNCHANGED)
# --------------------------------------------------
def run_pathway_batch(
    expr_df: pd.DataFrame,
    gene_set: str | Path = "KEGG",
    batch_size: int = 200,
) -> pd.DataFrame:

    if gene_set == "KEGG":
        gene_set = _project_root() / "data" / "pathways" / "kegg_2025.gmt"
    gene_set = Path(gene_set)

    if not gene_set.exists():
        raise FileNotFoundError(f"Gene set file not found: {gene_set}")

    expr = expr_df.drop(
        columns=["caseID", "cancer_type", "surv_class", "y"],
        errors="ignore",
    )

    print("[Pathways] Expression matrix:", expr.shape)

    expr_t = expr.T
    expr_t.columns = expr_t.columns.astype(str)

    all_scores = []

    for i in range(0, expr_t.shape[1], batch_size):
        batch = expr_t.iloc[:, i : i + batch_size].astype(float)
        print(f"[Pathways] ssGSEA batch {i}-{i + batch.shape[1]}")

        enr = gp.ssgsea(
            data=batch,
            gene_sets=str(gene_set),
            sample_norm_method="rank",
            scale=True,
            outdir=None,
            min_size=1,
            max_size=10000,
        )

        batch_scores = enr.res2d.pivot(index="Term", columns="Name", values="NES")
        all_scores.append(batch_scores)

    pathway_scores = pd.concat(all_scores, axis=1).T
    print("[Pathways] Final matrix:", pathway_scores.shape)

    return pathway_scores


# --------------------------------------------------
# CLI
# --------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Compute ssGSEA pathway scores")
    parser.add_argument("--input", required=True, type=Path, help="Mapped expression parquet")
    parser.add_argument("--output", required=True, type=Path, help="Pathway scores parquet")
    parser.add_argument("--gene-set", default="KEGG", help="Gene set (KEGG or .gmt path)")
    parser.add_argument("--batch-size", type=int, default=200)

    args = parser.parse_args()

    print(f"[Pathways] Loading: {args.input}")
    df = pd.read_parquet(args.input)

    scores = run_pathway_batch(
        expr_df=df,
        gene_set=args.gene_set,
        batch_size=args.batch_size,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(args.output)

    print(f"[Pathways] Saved pathway scores to: {args.output}")


if __name__ == "__main__":
    main()
