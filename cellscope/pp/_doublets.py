from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .. import _logging as feedback
from .. import _r as r
from .._core import _groups, _labels, counts, modality, record, sync_obs
from .._device import cpu_only, requested_device


def doublets(data, *, mod="gex", layer="counts", batch_key=None, **kwargs):
    """Run Scrublet on raw counts, copying only its observation annotations back."""
    import scanpy as sc
    from anndata import AnnData

    adata = modality(data, mod)
    working = AnnData(counts(adata, layer).copy(), obs=adata.obs.copy(), var=adata.var.copy())
    sc.pp.scrublet(working, batch_key=batch_key, **kwargs)
    for key in ("doublet_score", "predicted_doublet"):
        adata.obs[key] = working.obs[key]
    adata.uns["scrublet"] = working.uns["scrublet"]
    record(adata, "doublets", {"layer": layer, "batch_key": batch_key}, backend="scanpy")
    sync_obs(data, mod)
    return data


def scdblfinder(
    data, *, mod="gex", layer="counts", batch_key=None, random_state=0,
    backend="r", device=None, use_gpu=None, clusters_key=None, **kwargs,
):
    """Annotate cells using Bioconductor scDblFinder on raw UMI counts.

    batch_key identifies capture libraries. Use scDblFinder for optional
    singlet filtering. Additional options are passed to the R function.
    """
    if backend != "r":
        raise ValueError("scdblfinder uses Bioconductor scDblFinder; use backend='r'")
    device = "cpu" if device is None and use_gpu is None else requested_device(device, use_gpu)
    cpu_only("scDblFinder", device=device)
    adata = modality(data, mod)
    groups = _groups(adata, batch_key)
    samples = None if batch_key is None else _labels(adata, batch_key)
    if {"sce", "samples", "BPPARAM", "returnType"}.intersection(kwargs):
        raise ValueError("Use batch_key for samples; sce, BPPARAM and returnType are managed by cellscope")
    if clusters_key is not None:
        if "clusters" in kwargs:
            raise ValueError("Specify only one of clusters_key and clusters")
        kwargs["clusters"] = _labels(adata, clusters_key)
    kwargs.setdefault("verbose", feedback.info_enabled())
    matrix = sparse.csc_matrix(counts(adata, layer).T)
    result = r._call(
        """function(x, cells, genes, samples, seed, options) {
        set.seed(seed)
        dimnames(x) <- list(genes, cells)
        sce <- SingleCellExperiment::SingleCellExperiment(list(counts=x))
        message(sprintf("scDblFinder: detecting doublets in %d capture(s), %d cells",
                        if (is.null(samples)) 1L else length(unique(samples)), ncol(x)))
        bp <- BiocParallel::SerialParam(RNGseed=seed,
            progressbar=isTRUE(options$verbose) && length(unique(samples)) > 1L)
        sce <- do.call(scDblFinder::scDblFinder, c(list(sce=sce, samples=samples,
                        returnType="sce", BPPARAM=bp), options))
        list(cells=colnames(sce), score=sce$scDblFinder.score,
             class=as.character(sce$scDblFinder.class),
             threshold=S4Vectors::metadata(sce)$scDblFinder.threshold,
             version=as.character(utils::packageVersion("scDblFinder")))
    }""",
        packages=["scDblFinder", "SingleCellExperiment", "BiocParallel"],
        x=matrix,
        cells=adata.obs_names,
        genes=adata.var_names,
        samples=samples,
        seed=random_state,
        options=kwargs,
    )
    cells = pd.Index(result["cells"])
    if not cells.is_unique or len(cells) != adata.n_obs or not cells.isin(adata.obs_names).all():
        raise ValueError("scDblFinder returned cells that do not match the input barcodes")
    scores = pd.Series(result["score"], index=cells, dtype=float).reindex(adata.obs_names)
    classes = pd.Series(result["class"], index=cells, dtype="string").reindex(adata.obs_names)
    if not np.isfinite(scores).all() or not scores.between(0, 1).all():
        raise ValueError("scDblFinder returned invalid scores")
    if not classes.isin(["singlet", "doublet"]).all():
        raise ValueError("scDblFinder returned invalid classes")
    adata.obs["scDblFinder_score"] = scores
    adata.obs["scDblFinder_class"] = pd.Categorical(classes)
    adata.obs["predicted_doublet"] = classes.eq("doublet").to_numpy(dtype=bool)
    threshold = result["threshold"]
    if isinstance(threshold, pd.Series):
        adata.uns["scDblFinder_thresholds"] = {str(k): float(v) for k, v in threshold.items()}
    elif threshold is not None and len(threshold) == 1:
        adata.uns["scDblFinder_thresholds"] = dict.fromkeys(groups, float(threshold[0]))
    else:
        adata.uns.pop("scDblFinder_thresholds", None)
    record(
        adata,
        "scdblfinder",
        {"layer": layer, "batch_key": batch_key, "random_state": random_state,
         "clusters_key": clusters_key or "", "device": "cpu"},
        backend="R:scDblFinder",
    )
    adata.uns["cellscope"]["scdblfinder"]["r_packages"] = {"scDblFinder": str(result["version"][0])}
    sync_obs(data, mod)
    return data


def scDblFinder(
    data, *, batch_key=None, layer=None, random_state=0, remove_doublets=False,
    mod="gex", device=None, **kwargs,
):
    """Use Bioconductor scDblFinder per capture, defaulting to counts in X.

    Always annotate all input cells first. With remove_doublets=True the returned
    object is a subset; all calls are retained in uns['scDblFinder_all_calls'].
    """

    adata = modality(data, mod)
    if batch_key is None and any(
        key in adata.obs and adata.obs[key].nunique() > 1 for key in ("library_id", "sample_id")
    ):
        raise ValueError("Multiple libraries detected; supply batch_key explicitly")
    scdblfinder(data, mod=mod, layer=layer, batch_key=batch_key,
                random_state=random_state, device=device, **kwargs)
    columns = ["scDblFinder_score", "scDblFinder_class", "predicted_doublet"]
    if batch_key is not None:
        columns.insert(0, batch_key)
    adata.uns["scDblFinder_all_calls"] = adata.obs[list(dict.fromkeys(columns))].copy()
    if remove_doublets:
        if adata.obs["predicted_doublet"].all():
            raise ValueError("All cells were predicted doublets; inspect scores before filtering")
        removed = int(adata.obs["predicted_doublet"].sum())
        feedback.info(f"scDblFinder | removing {removed:,}/{adata.n_obs:,} predicted doublets; all calls retained in uns")
        return data[adata.obs_names[~adata.obs["predicted_doublet"]]].copy()
    return data
