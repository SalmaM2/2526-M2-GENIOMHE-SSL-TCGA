# src/eda.py

from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ------------------------------------------------------------
# Utils
# ------------------------------------------------------------
def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _extract_caseid_from_cases(cases: pd.Series) -> pd.Series:
    """
    Extract TCGA caseID from 'cases' column.
    Example:
      mRNA|TCGA-XX-YYYY-01A-...|mRNA_coding|...
      -> TCGA-XX-YYYY-01A-...
    """
    return (
        cases.astype(str)
        .str.split("|", expand=True)
        .iloc[:, 1]
        .str.strip()
    )


# ------------------------------------------------------------
# Main EDA
# ------------------------------------------------------------
def run_eda(
    expr_path: str | Path,
    label_path: str | Path,
    out_dir: str | Path,
    label_col: str = "cancer_type",
    pca_top_genes: int = 5000,
    random_state: int = 42,
    show_plots: bool = False,
) -> dict:
    """
    Run simple EDA on raw TCGA expression data.

    Parameters
    ----------
    expr_path : parquet
        Raw expression matrix (must contain 'caseID' + ENSG columns)
    label_path : parquet
        Label file (must contain 'cases' + label_col)
    out_dir : Path
        Output directory
    """

    expr_path = Path(expr_path)
    label_path = Path(label_path)
    out_dir = Path(out_dir)
    _ensure_dir(out_dir)

    # --------------------------------------------------------
    # 1) Load data
    # --------------------------------------------------------
    print(f"[EDA] Loading expression data: {expr_path}")
    X = pd.read_parquet(expr_path)

    print(f"[EDA] Loading labels: {label_path}")
    Y = pd.read_parquet(label_path)

    if "caseID" not in X.columns:
        raise ValueError("Expression file must contain 'caseID' column")

    if label_col not in Y.columns:
        raise ValueError(f"Label file must contain '{label_col}' column")

    if "cases" not in Y.columns:
        raise ValueError("Label file must contain 'cases' column")

    # --------------------------------------------------------
    # 2) Build caseID in labels
    # --------------------------------------------------------
    Y = Y.copy()
    Y["caseID"] = _extract_caseid_from_cases(Y["cases"])
    Y = Y.dropna(subset=["caseID"])

    # --------------------------------------------------------
    # 3) Merge
    # --------------------------------------------------------
    df = X.merge(Y[["caseID", label_col]], on="caseID", how="inner")
    merged_shape = df.shape
    print(f"[EDA] Merged shape: {merged_shape}")

    # --------------------------------------------------------
    # 4) Gene columns
    # --------------------------------------------------------
    gene_cols = [c for c in df.columns if isinstance(c, str) and c.startswith("ENSG")]
    if len(gene_cols) == 0:
        raise ValueError("No ENSG gene columns found")

    # --------------------------------------------------------
    # 5) Class distribution
    # --------------------------------------------------------
    class_counts = (
        df[label_col]
        .astype(str)
        .value_counts()
        .rename_axis(label_col)
        .reset_index(name="count")
    )

    fig_counts = plt.figure(figsize=(8, 6))
    plt.barh(class_counts[label_col], class_counts["count"])
    plt.xlabel("Count")
    plt.ylabel(label_col)
    plt.title(f"Class distribution ({label_col})")
    plt.gca().invert_yaxis()
    fig_counts.tight_layout()

    counts_png = out_dir / "class_distribution.png"
    counts_csv = out_dir / "class_distribution.csv"
    fig_counts.savefig(counts_png, dpi=200)
    class_counts.to_csv(counts_csv, index=False)

    if not show_plots:
        plt.close(fig_counts)

    # --------------------------------------------------------
    # 6) PCA (PC1 vs PC2)
    # --------------------------------------------------------
    var = df[gene_cols].var(axis=0)
    top_genes = var.sort_values(ascending=False).head(pca_top_genes).index

    Z = df[top_genes].to_numpy(dtype=np.float32)
    Z = StandardScaler().fit_transform(Z)

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(Z)

    pca_df = pd.DataFrame(coords, columns=["PC1", "PC2"])
    pca_df[label_col] = df[label_col].astype(str).values

    fig_pca = plt.figure(figsize=(7, 5))
    for lbl, sub in pca_df.groupby(label_col):
        plt.scatter(sub["PC1"], sub["PC2"], s=10, alpha=0.6, label=lbl)

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA (PC1 vs PC2)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    fig_pca.tight_layout()

    pca_png = out_dir / "pca_pc1_pc2.png"
    fig_pca.savefig(pca_png, dpi=200)

    if not show_plots:
        plt.close(fig_pca)

    # --------------------------------------------------------
    # 7) Summary
    # --------------------------------------------------------
    summary_path = out_dir / "eda_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"Expression file: {expr_path}\n")
        f.write(f"Label file: {label_path}\n")
        f.write(f"Merged shape: {merged_shape}\n")
        f.write(f"Number of genes: {len(gene_cols)}\n")
        f.write(f"PCA top genes: {pca_top_genes}\n")

    return {
        "merged_shape": merged_shape,
        "df_head": df.head(3),
        "class_distribution": class_counts,
        "paths": {
            "class_distribution_png": str(counts_png),
            "class_distribution_csv": str(counts_csv),
            "pca_png": str(pca_png),
            "summary_txt": str(summary_path),
        },
    }


# ------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run EDA on TCGA expression data")
    parser.add_argument("--expr", required=True, help="Expression parquet")
    parser.add_argument("--labels", required=True, help="Labels parquet")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--label-col", default="cancer_type")
    parser.add_argument("--pca-top-genes", type=int, default=5000)

    args = parser.parse_args()

    run_eda(
        expr_path=args.expr,
        label_path=args.labels,
        out_dir=args.out,
        label_col=args.label_col,
        pca_top_genes=args.pca_top_genes,
        show_plots=False,
    )
