# src/mapping.py
from __future__ import annotations

from typing import Iterable
import pandas as pd

try:
    from mygene import MyGeneInfo
except ImportError as e:
    raise ImportError(
        "Missing dependency: mygene. Install with: pip install mygene"
    ) from e


# Remove a few problematic ENSG IDs before mapping
REMOVE_ENSG = {
    "ENSG00000243519",  # immunoglobin pseudogene
    "ENSG00000285188",  # non-canonical PDE4C
    "ENSG00000285777",  # non-canonical ANKRD45
    "ENSG00000285458",  # non-canonical C4orf36
    "ENSG00000286112",  # non-canonical KYAT1
}


def _get_gene_cols(df: pd.DataFrame, gene_prefix: str = "ENSG") -> list[str]:
    return [c for c in df.columns if isinstance(c, str) and c.startswith(gene_prefix)]


def run_mapping(
    expr_df: pd.DataFrame,
    gene_prefix: str = "ENSG",
    remove_ensg: Iterable[str] = REMOVE_ENSG,
    aggregate_duplicates: bool = True,
) -> pd.DataFrame:
    """
    Map ENSG gene IDs -> HGNC symbols (human).

    Parameters
    ----------
    expr_df : pd.DataFrame
        Samples x Genes (+ optional metadata columns like caseID, y, cancer_type)
    gene_prefix : str
        Prefix that identifies gene columns (default: "ENSG")
    remove_ensg : Iterable[str]
        ENSG IDs to remove before mapping.
    aggregate_duplicates : bool
        If multiple ENSGs map to same symbol, aggregate them by mean.

    Returns
    -------
    pd.DataFrame
        Same rows, gene columns renamed to symbols when possible.
    """
    df = expr_df.copy()

    gene_cols = _get_gene_cols(df, gene_prefix=gene_prefix)
    if not gene_cols:
        # Already mapped? Just return as-is.
        return df

    # remove unwanted ENSGs
    remove_ensg = set(remove_ensg)
    gene_cols = [g for g in gene_cols if g not in remove_ensg]
    df = df[[c for c in df.columns if c not in _get_gene_cols(df, gene_prefix=gene_prefix)] + gene_cols]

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

    # build ENSG -> symbol dict (fallback to original ENSG if missing)
    ens_to_symbol: dict[str, str] = {}
    for item in mapping:
        q = item.get("query")
        sym = item.get("symbol")
        if isinstance(q, str) and isinstance(sym, str) and sym.strip():
            ens_to_symbol[q] = sym.strip()

    # rename gene cols
    rename_dict = {g: ens_to_symbol.get(g, g) for g in gene_cols}
    df = df.rename(columns=rename_dict)

    # handle duplicates after mapping (multiple ENSG -> same symbol)
    if aggregate_duplicates:
        gene_like = [c for c in df.columns if isinstance(c, str) and c not in set(expr_df.columns) or True]
        # Identify numeric columns only (genes), keep metadata untouched
        meta_cols = [c for c in df.columns if c not in rename_dict.values() and c not in rename_dict.keys() and not (isinstance(c, str) and c.startswith(gene_prefix))]
        # More robust: define genes as numeric columns except known meta columns
        known_meta = {"caseID", "cancer_type", "surv_class", "y"}
        meta_cols = [c for c in df.columns if c in known_meta or c == "caseID"]

        gene_cols2 = [c for c in df.columns if c not in meta_cols]
        # aggregate duplicates in gene_cols2
        genes_df = df[gene_cols2]
        if genes_df.columns.duplicated().any():
            genes_df = genes_df.groupby(level=0, axis=1).mean()
            df = pd.concat([df[meta_cols], genes_df], axis=1)

    return df
