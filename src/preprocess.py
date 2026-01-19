# src/preprocess.py
"""
Preprocessing step for the TCGA SSL project.

This script:
- Loads expression and label parquet files
- Builds a consistent caseID
- Merges expression and labels
- Scales ALL gene features using StandardScaler
- Performs a stratified split into:
    * SSL pretraining set
    * Fine-tuning set
    * Test set
- Saves all outputs to disk along with configuration files
"""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
import joblib


# ---------------------------------------------------------------------
# Reproducibility utilities
# ---------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """
    Set random seed for reproducibility.

    This ensures that:
    - NumPy operations are deterministic
    - Stratified splits are reproducible
    """
    import random
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
def _ensure_dir(p: Path) -> None:
    """Create directory if it does not exist."""
    p.mkdir(parents=True, exist_ok=True)


def _make_caseid_from_cases(labels: pd.DataFrame, cases_col: str = "cases") -> pd.Series:
    """
    Extract caseID from the 'cases' column.

    Expected format:
        cases = "...|TCGA-XX-YYYY|..."

    caseID = second field after splitting by '|'
    """
    if cases_col not in labels.columns:
        raise ValueError(
            f"Label file must contain column '{cases_col}'. "
            f"Found columns: {list(labels.columns)[:20]}"
        )

    return (
        labels[cases_col]
        .astype(str)
        .str.split("|", expand=True)
        .iloc[:, 1]
        .str.strip()
    )


def _get_gene_cols(df: pd.DataFrame, gene_prefix: str = "ENSG") -> list[str]:
    """Return all gene columns (default: Ensembl IDs starting with 'ENSG')."""
    return [c for c in df.columns if isinstance(c, str) and c.startswith(gene_prefix)]


# ---------------------------------------------------------------------
# Main preprocessing logic
# ---------------------------------------------------------------------
def run_preprocess(
    expr_path: str | Path,
    label_path: str | Path,
    out_dir: str | Path,
    label_col: str = "cancer_type",
    ssl_frac: float = 0.70,
    finetune_frac: float = 0.15,
    test_frac: float = 0.15,
    random_state: int = 42,
    gene_prefix: str = "ENSG",
) -> dict:
    """
    Run the full preprocessing pipeline.

    Important design choices:
    - All genes are kept
    - Scaling is fitted on all samples (unsupervised)
    - Splits are stratified by cancer type
    """

    # -----------------------------------------------------------------
    # Reproducibility
    # -----------------------------------------------------------------
    set_seed(random_state)

    # -----------------------------------------------------------------
    # Sanity checks
    # -----------------------------------------------------------------
    total = ssl_frac + finetune_frac + test_frac
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"Fractions must sum to 1. Got {total}")

    expr_path = Path(expr_path)
    label_path = Path(label_path)
    out_dir = Path(out_dir)
    _ensure_dir(out_dir)

    # -----------------------------------------------------------------
    # 1) Load data
    # -----------------------------------------------------------------
    X = pd.read_parquet(expr_path)
    Y = pd.read_parquet(label_path)

    if "caseID" not in X.columns:
        raise ValueError(
            "Expression file must contain a 'caseID' column."
        )

    # -----------------------------------------------------------------
    # 2) Build caseID in labels (if missing)
    # -----------------------------------------------------------------
    Y = Y.copy()
    if "caseID" not in Y.columns:
        Y["caseID"] = _make_caseid_from_cases(Y, cases_col="cases")

    Y = Y.dropna(subset=["caseID"])

    if label_col not in Y.columns:
        raise ValueError(
            f"Label column '{label_col}' not found in labels file."
        )

    # -----------------------------------------------------------------
    # 3) Merge expression and labels
    # -----------------------------------------------------------------
    merged = X.merge(
        Y[["caseID", label_col]],
        on="caseID",
        how="inner",
    )

    if merged.empty:
        raise ValueError(
            "Merge resulted in 0 rows. Check caseID consistency."
        )

    merged[label_col] = merged[label_col].astype(str)

    # -----------------------------------------------------------------
    # 4) Encode labels
    # -----------------------------------------------------------------
    classes = sorted(merged[label_col].unique())
    label_to_id = {c: i for i, c in enumerate(classes)}
    merged["y"] = merged[label_col].map(label_to_id).astype(int)

    mapping_df = pd.DataFrame({
        "cancer_type": classes,
        "y": [label_to_id[c] for c in classes],
    })
    mapping_df.to_csv(out_dir / "label_mapping.csv", index=False)

    # -----------------------------------------------------------------
    # 5) Select gene columns
    # -----------------------------------------------------------------
    gene_cols = _get_gene_cols(merged, gene_prefix=gene_prefix)
    if not gene_cols:
        raise ValueError(f"No gene columns starting with '{gene_prefix}' found.")

    merged = merged[["caseID"] + gene_cols + [label_col, "y"]].copy()

    # -----------------------------------------------------------------
    # 6) Scale ALL genes (fit on all samples)
    # -----------------------------------------------------------------
    scaler = StandardScaler(with_mean=True, with_std=True)

    Z = merged[gene_cols].to_numpy(dtype=np.float32)
    Z_scaled = scaler.fit_transform(Z).astype(np.float32)

    merged.loc[:, gene_cols] = Z_scaled

    joblib.dump(
        {"scaler": scaler, "gene_cols": gene_cols},
        out_dir / "scaler.joblib",
    )

    # -----------------------------------------------------------------
    # 7) Stratified splits
    # -----------------------------------------------------------------
    y_all = merged["y"].to_numpy()
    n = len(merged)

    # 7a) Test split
    sss_test = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_frac,
        random_state=random_state,
    )
    idx_rest, idx_test = next(sss_test.split(np.zeros(n), y_all))
    df_rest = merged.iloc[idx_rest].reset_index(drop=True)
    df_test = merged.iloc[idx_test].reset_index(drop=True)

    # 7b) SSL vs finetune split
    finetune_frac_in_rest = finetune_frac / (1.0 - test_frac)
    sss_ft = StratifiedShuffleSplit(
        n_splits=1,
        test_size=finetune_frac_in_rest,
        random_state=random_state + 1,
    )
    idx_ssl, idx_ft = next(
        sss_ft.split(np.zeros(len(df_rest)), df_rest["y"].to_numpy())
    )

    df_pretrain = df_rest.iloc[idx_ssl].reset_index(drop=True)
    df_finetune = df_rest.iloc[idx_ft].reset_index(drop=True)

    # -----------------------------------------------------------------
    # 8) Save splits
    # -----------------------------------------------------------------
    df_pretrain.to_parquet(out_dir / "pretrain.parquet", index=False)
    df_finetune.to_parquet(out_dir / "finetune.parquet", index=False)
    df_test.to_parquet(out_dir / "test.parquet", index=False)

    # -----------------------------------------------------------------
    # 9) Save configuration
    # -----------------------------------------------------------------
    config = {
        "expr_path": str(expr_path),
        "label_path": str(label_path),
        "label_col": label_col,
        "ssl_frac": ssl_frac,
        "finetune_frac": finetune_frac,
        "test_frac": test_frac,
        "random_state": random_state,
        "n_total_after_merge": int(len(merged)),
        "n_ssl": int(len(df_pretrain)),
        "n_finetune": int(len(df_finetune)),
        "n_test": int(len(df_test)),
        "n_genes_used": int(len(gene_cols)),
        "scaling": "StandardScaler fit on ALL samples",
    }

    (out_dir / "preprocess_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    return {
        "shapes": {
            "pretrain": df_pretrain.shape,
            "finetune": df_finetune.shape,
            "test": df_test.shape,
        },
        "paths": {
            "pretrain": str(out_dir / "pretrain.parquet"),
            "finetune": str(out_dir / "finetune.parquet"),
            "test": str(out_dir / "test.parquet"),
            "label_mapping": str(out_dir / "label_mapping.csv"),
            "scaler": str(out_dir / "scaler.joblib"),
            "config": str(out_dir / "preprocess_config.json"),
        },
    }


# ---------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Preprocessing pipeline for TCGA SSL project"
    )
    parser.add_argument("--expr", required=True, help="Expression parquet file")
    parser.add_argument("--labels", required=True, help="Labels parquet file")
    parser.add_argument("--out", required=True, help="Output directory")

    parser.add_argument("--label_col", default="cancer_type")
    parser.add_argument("--ssl_frac", type=float, default=0.70)
    parser.add_argument("--finetune_frac", type=float, default=0.15)
    parser.add_argument("--test_frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    result = run_preprocess(
        expr_path=args.expr,
        label_path=args.labels,
        out_dir=args.out,
        label_col=args.label_col,
        ssl_frac=args.ssl_frac,
        finetune_frac=args.finetune_frac,
        test_frac=args.test_frac,
        random_state=args.seed,
    )

    # Save CLI config
    cli_config_path = Path(args.out) / "preprocess_cli_config.json"
    cli_config_path.write_text(
        json.dumps(vars(args), indent=2),
        encoding="utf-8",
    )

    print("[Preprocess] Completed successfully")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()