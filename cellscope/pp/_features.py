from __future__ import annotations

import numpy as np

from .. import _logging as feedback
from .. import _r as r
from .._core import counts, modality, record
from .._device import execution_backend, run_scanpy


def highly_variable_genes(data, *, mod="gex", n_top_genes=2000, batch_key=None, device=None, **kwargs):
    adata = modality(data, mod)
    run_scanpy(
        adata, "pp", "highly_variable_genes", device=device,
        n_top_genes=min(n_top_genes, adata.n_vars),
        batch_key=batch_key,
        subset=False,
        **kwargs,
    )
    if kwargs.get("inplace", True) and "highly_variable" in adata.var:
        feedback.info(f"HVG selection | {int(adata.var['highly_variable'].sum()):,} genes selected")
    record(
        adata,
        "highly_variable_genes",
        {"n_top_genes": n_top_genes, "batch_key": batch_key},
        backend=execution_backend(adata, "pp", "highly_variable_genes"),
    )
    return data


def pearson_hvg(data, *, mod="gex", layer="counts", n_top_genes=2000, batch_key=None, **kwargs):
    """Select genes with Scanpy's analytic Pearson-residual variance model."""
    import scanpy as sc

    adata = modality(data, mod)
    counts(adata, layer)
    sc.experimental.pp.highly_variable_genes(
        adata,
        layer=layer,
        n_top_genes=min(n_top_genes, adata.n_vars),
        batch_key=batch_key,
        subset=False,
        **kwargs,
    )
    record(
        adata,
        "pearson_hvg",
        {"layer": layer, "batch_key": batch_key, "n_top_genes": n_top_genes},
        backend="scanpy",
    )
    return data


def deviance_features(
    data, *, mod="gex", layer="counts", n_top_genes=4000, key_added="highly_deviant", **kwargs
):
    """Select genes using R scry binomial deviance on raw counts."""
    if n_top_genes < 1:
        raise ValueError("n_top_genes must be positive")
    adata = modality(data, mod)
    values = r._call(
        """function(x, options) {
        sce <- SingleCellExperiment::SingleCellExperiment(list(counts=x))
        sce <- do.call(scry::devianceFeatureSelection, c(list(object=sce, assay="counts"), options))
        SummarizedExperiment::rowData(sce)$binomial_deviance
    }""",
        packages=["scry", "SingleCellExperiment"],
        x=counts(adata, layer).T,
        options=kwargs,
    )
    values = np.asarray(values).ravel()
    selected = np.argsort(np.where(np.isfinite(values), values, -np.inf))[
        -min(n_top_genes, adata.n_vars) :
    ]
    mask = np.zeros(adata.n_vars, dtype=bool)
    mask[selected] = np.isfinite(values[selected])
    adata.var["binomial_deviance"], adata.var[key_added] = values, mask
    r.record_r(adata, key_added, {"layer": layer, "n_top_genes": n_top_genes}, ["scry"])
    return data
