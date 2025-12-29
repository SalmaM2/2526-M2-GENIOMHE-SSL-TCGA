# src/eda.py
from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# Optional: TCGA short codes -> nicer names
TCGA_PRETTY = {
    "TCGA-BRCA": "Breast (BRCA)",
    "TCGA-LUAD": "Lung Adenocarcinoma (LUAD)",
    "TCGA-LUSC": "Lung Squamous (LUSC)",
    "TCGA-COAD": "Colon (COAD)",
    "TCGA-READ": "Rectum (READ)",
    "TCGA-PRAD": "Prostate (PRAD)",
    "TCGA-THCA": "Thyroid (THCA)",
    "TCGA-UCEC": "Endometrial (UCEC)",
    "TCGA-KIRC": "Kidney Clear Cell (KIRC)",
    "TCGA-HNSC": "Head & Neck (HNSC)",
    "TCGA-SKCM": "Melanoma (SKCM)",
    "TCGA-OV": "Ovary (OV)",
    "TCGA-STAD": "Stomach (STAD)",
}


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _make_caseid_from_cases(labels: pd.DataFrame, cases_col: str = "cases") -> pd.Series:
    """
    Replicates your Colab logic:
    caseID is the middle token between pipes in 'cases'
    e.g. "mRNA|TCGA-XX-YYYY-...|mRNA_coding|..." -> "TCGA-XX-YYYY-..."
    """
    if cases_col not in labels.columns:
        raise ValueError(f"labels parquet must contain a '{cases_col}' column. Found: {list(labels.columns)}")

    caseid = (
        labels[cases_col]
        .astype(str)
        .str.split("|", expand=True)
        .iloc[:, 1]  # middle token
        .str.strip()
    )
    return caseid


def run_eda(
    expr_path: str | Path,
    label_path: str | Path,
    out_dir: str | Path,
    pca_top_genes: int = 5000,
    label_for_color: str = "cancer_type", 
    show_plots: bool = False,              
) -> dict:
    expr_path = Path(expr_path)
    label_path = Path(label_path)
    out_dir = Path(out_dir)
    _ensure_dir(out_dir)

    # -------------------
    # 1) Load
    # -------------------
    X = pd.read_parquet(expr_path)
    Y = pd.read_parquet(label_path)

    # X expected: has 'caseID' + many ENSG columns
    if "caseID" not in X.columns:
        raise ValueError(f"Expression parquet must contain 'caseID'. Found: {list(X.columns)[:20]} ...")

    # -------------------
    # 2) Build caseID in labels (Colab logic)
    # -------------------
    Y = Y.copy()
    if "caseID" not in Y.columns:
        Y["caseID"] = _make_caseid_from_cases(Y, cases_col="cases")

    n_missing = int(Y["caseID"].isna().sum())
    if n_missing > 0:
        Y = Y.dropna(subset=["caseID"])

    # -------------------
    # 3) Merge on caseID (inner join)
    # -------------------
    merged = X.merge(Y, on="caseID", how="inner", suffixes=("_expr", "_label"))
    merged_shape = merged.shape

    # -------------------
    # 4) Identify gene columns (same idea as your Colab)
    # -------------------
    gene_cols = [c for c in X.columns if isinstance(c, str) and c.startswith("ENSG")]
    if len(gene_cols) == 0:
        raise ValueError("No ENSG gene columns found in expression matrix.")

    # Pick top genes by variance (fast + standard)
    var = merged[gene_cols].var(axis=0, numeric_only=True)
    top_gene_cols = var.sort_values(ascending=False).head(pca_top_genes).index.tolist()

    # -------------------
    # 5) PCA (PC1 vs PC2)
    # -------------------
    Z = merged[top_gene_cols].to_numpy(dtype=np.float32)

    Z = StandardScaler(with_mean=True, with_std=True).fit_transform(Z)
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(Z)

    pca_df = pd.DataFrame(coords, columns=["PC1", "PC2"])
    if label_for_color in merged.columns:
        pca_df["label"] = merged[label_for_color].astype(str)
    else:
        pca_df["label"] = "NA"

    fig_pca = plt.figure(figsize=(7, 5))
    ax = plt.gca()
    for lbl, sub in pca_df.groupby("label", sort=False):
        ax.scatter(sub["PC1"], sub["PC2"], s=10, alpha=0.7, label=lbl)
    ax.set_title("PCA: PC1 vs PC2")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left", fontsize=8)
    fig_pca.tight_layout()

    pca_path = out_dir / "pca_pc1_pc2.png"
    fig_pca.savefig(pca_path, dpi=200)

    # Prevent VS Code/Jupyter auto-displaying open figures (causes "double plots")
    if not show_plots:
        plt.close(fig_pca)

    # -------------------
    # 6) Class distribution (cancer_type)
    # -------------------
    fig_counts = None
    counts_df = pd.DataFrame()
    counts_path = out_dir / "cancer_type_counts.png"
    counts_csv = out_dir / "cancer_type_counts.csv"

    if "cancer_type" in merged.columns:
        counts = merged["cancer_type"].astype(str).value_counts()
        counts_df = counts.rename_axis("cancer_type").reset_index(name="count")
        counts_df["pretty_name"] = counts_df["cancer_type"].map(TCGA_PRETTY).fillna(counts_df["cancer_type"])

        fig_counts = plt.figure(figsize=(8, 6))
        ax2 = plt.gca()
        ax2.barh(counts_df["pretty_name"], counts_df["count"])
        ax2.set_title("Cancer Types (with Pretty Names)")
        ax2.set_xlabel("Count")
        ax2.invert_yaxis()
        fig_counts.tight_layout()

        fig_counts.savefig(counts_path, dpi=200)
        counts_df.to_csv(counts_csv, index=False)

        # Prevent auto-display duplicates
        if not show_plots:
            plt.close(fig_counts)

    # -------------------
    # 7) Save a small summary text
    # -------------------
    summary_txt = out_dir / "eda_summary.txt"
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write(f"expr_path: {expr_path}\n")
        f.write(f"label_path: {label_path}\n")
        f.write(f"merged_shape: {merged_shape}\n")
        f.write(f"n_genes_total: {len(gene_cols)}\n")
        f.write(f"pca_top_genes: {len(top_gene_cols)}\n")
        f.write(f"label_for_color: {label_for_color}\n")
        f.write(f"n_missing_caseID_in_labels_dropped: {n_missing}\n")

    # Return objects so main can display them (only once, under main's control)
    return {
        "merged_shape": merged_shape,
        "df_head": merged.head(3),
        "class_distribution": counts_df,
        "fig_pca": fig_pca,
        "fig_counts": fig_counts,
        "paths": {
            "pca_png": str(pca_path),
            "counts_png": str(counts_path),
            "counts_csv": str(counts_csv),
            "summary_txt": str(summary_txt),
        },
    }
