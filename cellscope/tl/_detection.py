"""Sample-level expression summaries for one gene."""

from numbers import Integral

import numpy as np
import pandas as pd
from scipy import sparse

from .._core import counts, modality


def _group_keys(adata, groupby, sample_col):
    keys = [groupby] if sample_col is None else [groupby, sample_col]
    if len(set(keys)) != len(keys):
        raise ValueError("Use different columns for groupby and sample_col")
    for key in keys:
        if key not in adata.obs or adata.obs[key].isna().any():
            raise ValueError(f"Nonmissing observation metadata required: {key}")
    return keys


def _gene_counts(adata, gene, layer):
    if gene not in adata.var_names:
        raise KeyError(f"Gene not found in var_names: {gene}")
    matrix = counts(adata, layer)
    if not getattr(matrix, "has_canonical_format", True):
        matrix = matrix.copy()
        matrix.sum_duplicates()
    col = matrix[:, [adata.var_names.get_loc(gene)]]
    values = col.toarray() if sparse.issparse(col) else col
    totals = np.asarray(matrix.sum(axis=1, dtype=np.float64)).ravel()
    return np.asarray(values, dtype=float).ravel(), totals


def gene_detection(
    data,
    gene,
    *,
    groupby="cell_type",
    sample_col="sample_id",
    layer="counts",
    min_cells=20,
    mod="gex",
):
    """Return one row per eligible sample and cell type, without subsampling.

    Counts above zero define detection. CPM uses summed counts across all
    features in each sample and type. Use layer=None for raw counts in X.
    The returned sample and cell_type columns contain the original labels.
    """
    adata = modality(data, mod)
    if sample_col is None:
        raise ValueError("A sample_col is required for sample-level estimates")
    _group_keys(adata, groupby, sample_col)
    if isinstance(min_cells, bool) or not isinstance(min_cells, Integral) or min_cells < 1:
        raise ValueError("min_cells must be a positive integer")
    values, totals = _gene_counts(adata, gene, layer)
    frame = pd.DataFrame(
        {
            "sample": adata.obs[sample_col],
            "cell_type": adata.obs[groupby],
            "positive": values > 0,
            "gene_counts": values,
            "total_counts": totals,
        }
    )
    result = (
        frame.groupby(["sample", "cell_type"], observed=True, sort=False)
        .agg(
            n_cells=("positive", "size"),
            n_positive=("positive", "sum"),
            gene_counts=("gene_counts", "sum"),
            total_counts=("total_counts", "sum"),
        )
        .reset_index()
    )
    result = result.loc[result.n_cells >= min_cells].reset_index(drop=True)
    if result.empty:
        raise ValueError("No sample and cell type combination meets min_cells")
    result["detection_pct"] = 100 * result.n_positive / result.n_cells
    result["cpm"] = 1e6 * result.gene_counts / result.total_counts.where(result.total_counts > 0)
    return result
