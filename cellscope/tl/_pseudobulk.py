from __future__ import annotations

import pandas as pd

from .._core import counts, dependency, modality, record


def pseudobulk(
    data,
    *,
    sample_col="sample_id",
    groups_col="cell_type",
    mod="gex",
    layer="counts",
    min_cells=10,
    metadata_cols=(),
    **kwargs,
):
    """Aggregate raw counts with decoupler; attach validated sample covariates."""
    dc = dependency("decoupler", "differential")
    adata = modality(data, mod)
    if min_cells < 1:
        raise ValueError("min_cells must be positive")
    correction = adata.uns.get("cellscope", {}).get("read_cellbender", {}).get("params", {})
    source = "provided"
    if layer is not None and layer == correction.get("corrected_layer"):
        source = "cellbender_corrected"
    elif layer is not None and layer == correction.get("raw_layer"):
        source = "observed"
    grouping_cols = [sample_col, *([groups_col] if groups_col is not None else [])]
    metadata_cols = list(dict.fromkeys(col for col in metadata_cols if col != sample_col))
    for col in (*grouping_cols, *metadata_cols):
        if col not in adata.obs or adata.obs[col].isna().any():
            raise ValueError(f"Nonmissing observation metadata required: {col}")
    metadata = adata.obs[[sample_col, *metadata_cols]].drop_duplicates()
    if metadata[sample_col].duplicated().any():
        raise ValueError("Sample covariates must be constant within each sample")
    from anndata import AnnData

    # Grouping comparisons must yield NumPy masks for decoupler sparse
    # indexing, including with Pandas 3/Arrow-backed string columns.
    working = AnnData(X=counts(adata, layer), obs=adata.obs.copy(), var=adata.var.copy())
    for col in grouping_cols:
        working.obs[col] = pd.Categorical(working.obs[col])
    result = dc.pp.pseudobulk(
        working, sample_col=sample_col, groups_col=groups_col, layer=None, mode="sum", **kwargs
    )
    if "psbulk_cells" in result.obs:
        result = result[result.obs["psbulk_cells"].ge(min_cells)].copy()
    indexed = metadata.set_index(sample_col)
    for col in metadata_cols:
        result.obs[col] = result.obs[sample_col].map(indexed[col])
    record(
        result,
        "pseudobulk",
        {
            "sample_col": sample_col,
            "groups_col": groups_col,
            "layer": layer,
            "count_source": source,
            "min_cells": min_cells,
        },
        backend="decoupler",
    )
    return result
