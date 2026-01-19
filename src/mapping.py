# src/mapping.py
from __future__ import annotations

from typing import Iterable
from pathlib import Path
import argparse
import pandas as pd

try:
    from mygene import MyGeneInfo
except ImportError as e:
    raise ImportError(
        "Missing dependency: mygene. Install with: pip install mygene"
    ) from e


# --------------------------------------------------
# Constants
# --------------------------------------------------
REMOVE_ENSG = {
    "ENSG00000243519",
    "ENSG00000285188",
    "ENSG00000285777",
    "ENSG00000285458",
    "ENSG00000286112",
}

KNOWN_META_COLS = {"caseID", "cancer_type", "surv_class", "y"}


# --------------------------------------------------
# Core logic
# --------------------------------------------------
def _get_gene_cols(df: pd.DataFrame, gene_prefix: str = "ENSG") -> list[str]:
    return [c for c in df.columns if isinstance(c, str) and c.startswith(gene_prefix)]


def run_mapping(
    expr_df: pd.DataFrame,
    gene_prefix: str = "ENSG",
    remove_ensg: Iterable[str] = REMOVE_ENSG,
    aggregate_duplicates: bool = True,
) -> pd.DataFrame:
    df = expr_df.copy()

    gene_cols = _get_gene_cols(df, gene_prefix=gene_prefix)
    if not gene_cols:
        return df

    remove_ensg = set(remove_ensg)
    gene_cols = [g for g in gene_cols if g not in remove_ensg]

    df = df[[c for c in df.columns if c not in _get_gene_cols(df, gene_prefix)] + gene_cols]

    mg = MyGeneInfo()
    mapping = mg.querymany(
        gene_cols,
        scopes="ensembl.gene",
        fields="symbol",
        species="human",
        as_dataframe=False,
        returnall=False,
        verbose=False,
    )

    ens_to_symbol = {}
    for item in mapping:
        q = item.get("query")
        sym = item.get("symbol")
        if isinstance(q, str) and isinstance(sym, str) and sym.strip():
            ens_to_symbol[q] = sym.strip()

    rename_dict = {g: ens_to_symbol.get(g, g) for g in gene_cols}
    df = df.rename(columns=rename_dict)

    if aggregate_duplicates:
        meta_cols = [c for c in df.columns if c in KNOWN_META_COLS]
        gene_cols2 = [c for c in df.columns if c not in meta_cols]

        genes_df = df[gene_cols2]
        if genes_df.columns.duplicated().any():
            genes_df = genes_df.groupby(level=0, axis=1).mean()
            df = pd.concat([df[meta_cols], genes_df], axis=1)

    return df


# --------------------------------------------------
# CLI
# --------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Map ENSG gene IDs to HGNC symbols")
    parser.add_argument("--input", required=True, type=Path, help="Input parquet file")
    parser.add_argument("--output", required=True, type=Path, help="Output parquet file")
    parser.add_argument("--gene-prefix", default="ENSG")
    parser.add_argument("--no-aggregate", action="store_true")

    args = parser.parse_args()

    print(f"[Mapping] Loading: {args.input}")
    df = pd.read_parquet(args.input)

    mapped_df = run_mapping(
        df,
        gene_prefix=args.gene_prefix,
        aggregate_duplicates=not args.no_aggregate,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mapped_df.to_parquet(args.output)

    print(f"[Mapping] Saved mapped data to: {args.output}")
    print(f"[Mapping] Shape: {mapped_df.shape}")


if __name__ == "__main__":
    main()
