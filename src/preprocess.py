# src/preprocess.py
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
import joblib


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _make_caseid_from_cases(labels: pd.DataFrame, cases_col: str = "cases") -> pd.Series:
    """
    caseID = cases.split('|')[1]
    """
    if cases_col not in labels.columns:
        raise ValueError(
            f"labels parquet must contain '{cases_col}'. Found: {list(labels.columns)[:20]}"
        )

    return (
        labels[cases_col]
        .astype(str)
        .str.split("|", expand=True)
        .iloc[:, 1]
        .str.strip()
    )


def _get_gene_cols(df: pd.DataFrame, gene_prefix: str = "ENSG") -> list[str]:
    return [c for c in df.columns if isinstance(c, str) and c.startswith(gene_prefix)]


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
      - Merge expr + labels on caseID (caseID extracted from cases.split('|')[1])
      - Keep ALL gene columns (no max_genes story)
      - Scale ALL genes with StandardScaler (fit on ALL samples, then transform)
      - Stratified split by label: 70% SSL pretrain, 15% finetune, 15% test
      - Save: pretrain.parquet, finetune.parquet, test.parquet (ALL SCALED)
      - Save: label_mapping.csv, scaler.joblib, preprocess_config.json
    """

    # --- checks
    total = ssl_frac + finetune_frac + test_frac
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"Fractions must sum to 1. Got {total}")

    expr_path = Path(expr_path)
    label_path = Path(label_path)
    out_dir = Path(out_dir)
    _ensure_dir(out_dir)

    # -------------------
    # 1) Load
    # -------------------
    X = pd.read_parquet(expr_path)
    Y = pd.read_parquet(label_path)

    if "caseID" not in X.columns:
        raise ValueError(f"Expression parquet must contain 'caseID'. Found: {list(X.columns)[:20]}")

    # -------------------
    # 2) Build caseID in labels
    # -------------------
    Y = Y.copy()
    if "caseID" not in Y.columns:
        Y["caseID"] = _make_caseid_from_cases(Y, cases_col="cases")
    Y = Y.dropna(subset=["caseID"])

    if label_col not in Y.columns:
        raise ValueError(f"Label column '{label_col}' not found. Found: {list(Y.columns)[:30]}")

    # -------------------
    # 3) Merge
    # -------------------
    merged = X.merge(Y[["caseID", label_col]], on="caseID", how="inner")
    if merged.empty:
        raise ValueError("Merge produced 0 rows. Check caseID extraction and inputs.")

    merged[label_col] = merged[label_col].astype(str)

    # -------------------
    # 4) Create y + label mapping
    # -------------------
    classes = sorted(merged[label_col].unique())
    label_to_id = {c: i for i, c in enumerate(classes)}
    merged["y"] = merged[label_col].map(label_to_id).astype(int)

    mapping_df = pd.DataFrame({"cancer_type": classes, "y": [label_to_id[c] for c in classes]})
    mapping_path = out_dir / "label_mapping.csv"
    mapping_df.to_csv(mapping_path, index=False)

    # -------------------
    # 5) Keep ALL genes (no selection)
    # -------------------
    gene_cols = _get_gene_cols(merged, gene_prefix=gene_prefix)
    if not gene_cols:
        raise ValueError(f"No gene columns starting with '{gene_prefix}' found.")

    merged = merged[["caseID"] + gene_cols + [label_col, "y"]].copy()

    # -------------------
    # 6) Scale ALL genes (fit on ALL samples)
    # -------------------
    scaler = StandardScaler(with_mean=True, with_std=True)
    Z = merged[gene_cols].to_numpy(dtype=np.float32)
    Zs = scaler.fit_transform(Z).astype(np.float32)
    merged.loc[:, gene_cols] = Zs

    scaler_path = out_dir / "scaler.joblib"
    joblib.dump({"scaler": scaler, "gene_cols": gene_cols}, scaler_path)

    # -------------------
    # 7) Stratified split: test (15%), then finetune (15%) from remaining
    # -------------------
    y_all = merged["y"].to_numpy()
    n = len(merged)

    # 7a) split off test
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=random_state)
    idx_rest, idx_test = next(sss_test.split(np.zeros(n), y_all))
    df_rest = merged.iloc[idx_rest].reset_index(drop=True)
    df_test = merged.iloc[idx_test].reset_index(drop=True)

    # 7b) split finetune from rest
    finetune_frac_in_rest = finetune_frac / (1.0 - test_frac)
    y_rest = df_rest["y"].to_numpy()
    sss_ft = StratifiedShuffleSplit(n_splits=1, test_size=finetune_frac_in_rest, random_state=random_state + 1)
    idx_ssl, idx_ft = next(sss_ft.split(np.zeros(len(df_rest)), y_rest))
    df_pretrain = df_rest.iloc[idx_ssl].reset_index(drop=True)
    df_finetune = df_rest.iloc[idx_ft].reset_index(drop=True)

    # -------------------
    # 8) Save splits (ALL SCALED)
    # -------------------
    pretrain_path = out_dir / "pretrain.parquet"
    finetune_path = out_dir / "finetune.parquet"
    test_path = out_dir / "test.parquet"

    df_pretrain.to_parquet(pretrain_path, index=False)
    df_finetune.to_parquet(finetune_path, index=False)
    df_test.to_parquet(test_path, index=False)

    # -------------------
    # 9) Save config
    # -------------------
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
    config_path = out_dir / "preprocess_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    return {
        "shapes": {
            "pretrain": df_pretrain.shape,
            "finetune": df_finetune.shape,
            "test": df_test.shape,
        },
        "paths": {
            "pretrain": str(pretrain_path),
            "finetune": str(finetune_path),
            "test": str(test_path),
            "label_mapping": str(mapping_path),
            "scaler": str(scaler_path),
            "config": str(config_path),
        },
    }
