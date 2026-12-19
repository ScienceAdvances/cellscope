from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .. import _logging as feedback
from .. import _r as r
from .._core import _labels, _output, counts, dependency, modality, record, sync_obs
from .._device import execution_backend, run_scanpy


def normalize(data, *, mod="gex", layer=None, target_sum=1e4, counts_layer="counts", device=None):
    """Preserve raw counts once and compute log1p normalized expression in X."""
    adata = modality(data, mod)
    if target_sum <= 0:
        raise ValueError("target_sum must be positive")
    if layer is None and counts_layer in adata.layers:
        layer = counts_layer
    matrix = counts(adata, layer)
    if counts_layer not in adata.layers:
        adata.layers[counts_layer] = matrix.copy()
    adata.X = matrix.copy()
    adata.uns.pop("log1p", None)
    feedback.progress(f"Normalization | library-size scaling to {target_sum:g}")
    run_scanpy(adata, "pp", "normalize_total", device=device, target_sum=target_sum)
    feedback.progress("Normalization | log1p transformation")
    run_scanpy(adata, "pp", "log1p", device=device)
    record(
        adata,
        "normalize",
        {"layer": layer, "target_sum": target_sum, "counts_layer": counts_layer},
        backend=execution_backend(adata, "pp", "log1p"),
    )
    return data


def pearson_residuals(
    data,
    *,
    mod="gex",
    layer="counts",
    key_added="pearson_residuals",
    theta=100,
    clip=None,
    **kwargs,
):
    """Store Scanpy analytic Pearson residuals in a layer; leave X and counts intact.

    These signed residuals are for dimension reduction, not count-model inference.
    The backend allocates a dense cells-by-genes residual matrix.
    """
    import scanpy as sc

    adata = modality(data, mod)
    counts(adata, layer)
    result = sc.experimental.pp.normalize_pearson_residuals(
        adata, layer=layer, theta=theta, clip=clip, inplace=False, **kwargs
    )
    _output(adata, result["X"], key_added)
    record(adata, key_added, {"layer": layer, "theta": theta, "clip": clip}, backend="scanpy")
    return data


def scran(
    data,
    *,
    cluster_key,
    mod="gex",
    layer="counts",
    min_mean=0.1,
    key_added="scran_normalization",
    **kwargs,
):
    """Use R scran pooled deconvolution factors, then store log1p(counts/factor).

    scranpy library-size/median normalization is a different method. This adapter
    uses scran::computeSumFactors, with serial R execution by default.
    """
    adata = modality(data, mod)
    matrix = counts(adata, layer)
    factors = r._call(
        """function(x, clusters, min_mean, options) {
        sce <- SingleCellExperiment::SingleCellExperiment(list(counts=x))
        fit <- do.call(scran::computeSumFactors, c(list(x=sce, clusters=clusters,
            min.mean=min_mean, BPPARAM=BiocParallel::SerialParam()), options))
        SingleCellExperiment::sizeFactors(fit)
    }""",
        packages=["scran", "SingleCellExperiment", "BiocParallel"],
        x=matrix.T,
        clusters=_labels(adata, cluster_key),
        min_mean=min_mean,
        options=kwargs,
    )
    factors = np.asarray(factors).ravel()
    if factors.shape != (adata.n_obs,) or not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError("scran returned nonpositive or invalid size factors")
    normalized = (
        sparse.diags(1 / factors) @ matrix
        if sparse.issparse(matrix)
        else np.asarray(matrix) / factors[:, None]
    )
    if sparse.issparse(normalized):
        normalized = normalized.tocsr()
        normalized.data = np.log1p(normalized.data)
    else:
        normalized = np.log1p(normalized)
    _output(adata, normalized, key_added)
    adata.obs["size_factors"] = factors
    r.record_r(
        adata,
        key_added,
        {"layer": layer, "cluster_key": cluster_key, "min_mean": min_mean},
        ["scran"],
    )
    sync_obs(data, mod)
    return data


def sctransform(
    data, *, mod="gex", layer="counts", backend="python", key_added="sct_residuals", **kwargs
):
    """Store SCTransform residuals and feature statistics using Python or R vst.

    Genes excluded by vst are represented by NaN in the layer and flagged by
    var['sct_modeled']; subset to modeled genes before PCA. Signed residuals
    are not normalized expression for marker testing or count models.
    """
    if backend not in {"python", "r"}:
        raise ValueError("backend must be 'python' or 'r'")
    adata = modality(data, mod)
    matrix = counts(adata, layer)
    if backend == "python":
        sct = dependency("sctransform", "normalization")
        fit = sct.vst(matrix.T, gene_names=list(adata.var_names), **kwargs)
        residuals = fit["y"]
        stats = fit["gene_attr"]
        record(adata, key_added, {"layer": layer, **kwargs}, backend="sctransform")
    else:
        fit = r._call(
            """function(x, genes, cells, options) {
            dimnames(x) <- list(genes, cells)
            fit <- do.call(sctransform::vst, c(list(umi=x), options))
            list(residuals=as.data.frame(fit$y), gene_attr=fit$gene_attr)
        }""",
            packages=["sctransform"],
            x=matrix.T,
            genes=adata.var_names,
            cells=adata.obs_names,
            options=kwargs,
        )
        residuals, stats = fit["residuals"], fit["gene_attr"]
        r.record_r(adata, key_added, {"layer": layer, **kwargs}, ["sctransform"])
    if not isinstance(residuals, pd.DataFrame):
        raise TypeError("Expected named genes-by-cells residuals from sctransform")
    # Python vst may use integer column labels; vst retains the input cell order.
    if residuals.shape[1] != adata.n_obs:
        raise ValueError("SCTransform changed the number of cells")
    residuals.columns = adata.obs_names
    adata.var["sct_modeled"] = adata.var_names.isin(residuals.index)
    _output(adata, residuals.reindex(adata.var_names).to_numpy().T, key_added)
    if isinstance(stats, pd.DataFrame):
        for col in stats:
            adata.var[f"sct_{col}"] = stats[col].reindex(adata.var_names)
    return data
