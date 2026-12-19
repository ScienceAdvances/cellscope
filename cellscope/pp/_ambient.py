from __future__ import annotations

from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from .. import _logging as feedback
from .. import _r as r
from .._core import _groups, _labels, _output, counts, dependency, modality, record, sync_obs


def soupx(
    data, raw=None, *, batch_key=None, raw_files=None, cluster_key=None,
    mod="gex", layer="auto", raw_layer=None, backend="python", contamination=None,
    key_added="soupx_counts", random_state=0, estimate_kwargs=None, adjust_kwargs=None,
    backup_layer="raw_counts", counts_layer="counts",
):
    """Remove ambient RNA with NiRuff's soupx-python.

    For a merged object, pass batch_key and raw_files (capture-library labels
    mapped to unfiltered 10x files). Counts default to X. Temporary clusters
    are computed separately per library unless cluster_key is supplied.
    After all libraries succeed, the input counts are copied to backup_layer
    and corrected counts replace X and counts_layer. Cells and genes keep
    their order. contamination can be a scalar or a per-library mapping.

    The single-library form soupx(data, raw, cluster_key=...) defaults to the
    counts layer and writes only key_added, preserving X.
    """
    options = {
        "mod": mod, "backend": backend, "key_added": key_added, "random_state": random_state,
        "estimate_kwargs": estimate_kwargs, "adjust_kwargs": adjust_kwargs,
    }
    if batch_key is None and raw_files is None:
        if raw is None or cluster_key is None:
            raise ValueError("Supply raw and cluster_key for single-library SoupX")
        return _soupx_library(
            data, raw, cluster_key=cluster_key, layer="counts" if layer == "auto" else layer,
            raw_layer=raw_layer, contamination=contamination, **options,
        )
    if raw is not None or raw_layer is not None or batch_key is None or not isinstance(raw_files, Mapping):
        raise ValueError("For merged SoupX, supply batch_key and a raw_files mapping of unfiltered 10x inputs")
    return _soupx_batches(
        data, raw_files, batch_key=batch_key, cluster_key=cluster_key,
        layer=None if layer == "auto" else layer, contamination=contamination,
        backup_layer=backup_layer, counts_layer=counts_layer, **options,
    )


def _soupx_clusters(matrix, random_state):
    import scanpy as sc

    working = AnnData(matrix.copy())
    if working.n_obs < 3 or working.n_vars < 2:
        raise ValueError("Automatic SoupX clustering needs at least three cells and two genes; supply cluster_key")
    sc.pp.normalize_total(working, target_sum=1e4)
    sc.pp.log1p(working)
    sc.pp.highly_variable_genes(working, n_top_genes=min(2000, working.n_vars))
    n_pcs = min(30, working.n_obs - 1, int(working.var["highly_variable"].sum()) - 1)
    if n_pcs < 1:
        raise ValueError("Too few variable genes for SoupX clustering; supply cluster_key")
    sc.pp.pca(working, n_comps=n_pcs, mask_var="highly_variable", random_state=random_state)
    sc.pp.neighbors(
        working, n_neighbors=min(15, working.n_obs - 1), use_rep="X_pca",
        transformer="sklearn", random_state=random_state,
    )
    sc.tl.leiden(
        working, flavor="igraph", directed=False, n_iterations=2, random_state=random_state,
    )
    return working.obs["leiden"].to_numpy()


def _soupx_batches(
    data, raw_files, *, batch_key, cluster_key, layer, contamination,
    backup_layer, counts_layer, **options,
):
    from .. import io

    mod = options["mod"]
    adata = modality(data, mod)
    groups = _groups(adata, batch_key)
    matrix = counts(adata, layer)
    if backup_layer in adata.layers or backup_layer == counts_layer:
        raise ValueError("SoupX backup layer already exists or conflicts with counts_layer")
    paths = {str(batch): Path(path) for batch, path in raw_files.items()}
    if len(paths) != len(raw_files):
        raise ValueError("raw_files library labels must be unique after conversion to strings")
    missing = [batch for batch in groups if batch not in paths or not paths[batch].exists()]
    if missing:
        raise ValueError(f"Missing unfiltered 10x input for SoupX libraries: {missing}")
    gene_ids = adata.var.get("gene_ids", adata.var.get("gene_id"))
    if gene_ids is None or gene_ids.isna().any() or not gene_ids.astype(str).is_unique:
        raise ValueError("Merged SoupX requires unique, nonmissing gene_ids or gene_id")

    blocks, order = [], []
    rho = np.empty(adata.n_obs)
    contamination_by_sample = {}
    labels = _labels(adata, cluster_key) if cluster_key is not None else None
    for index, (batch, positions) in enumerate(groups.items(), 1):
        with feedback.batch("SoupX", batch, index, len(groups), cells=len(positions)):
            library = AnnData(matrix[positions].copy(), obs=adata.obs.iloc[positions].copy())
            barcodes = library.obs.get("barcode", library.obs_names)
            barcodes = pd.Index(barcodes, dtype="string")
            if barcodes.isna().any() or not barcodes.is_unique or (barcodes == "").any():
                raise ValueError(f"{batch}: SoupX requires unique, nonempty barcodes within a library")
            library.obs_names = barcodes.astype(str)
            library.var_names = pd.Index(gene_ids.astype(str))
            library.obs["_soupx_cluster"] = (
                _soupx_clusters(library.X, options["random_state"]) if labels is None else labels[positions]
            )

            raw = io.read_10x(paths[batch], library_id="soupx")
            raw.obs_names = pd.Index(raw.obs["barcode"].astype(str))
            raw_ids = raw.var.get("gene_ids", raw.var.get("gene_id"))
            if raw_ids is None or raw_ids.isna().any() or not raw_ids.astype(str).is_unique:
                raise ValueError(f"{batch}: unfiltered SoupX input requires unique, nonmissing gene IDs")
            raw.var_names = pd.Index(raw_ids.astype(str))
            fraction = contamination.get(batch) if isinstance(contamination, Mapping) else contamination
            _soupx_library(
                library, raw, cluster_key="_soupx_cluster", layer=None, contamination=fraction, **options,
            )
            blocks.append(library.layers[options["key_added"]])
            order.extend(positions)
            rho[positions] = library.obs["soupx_contamination"].to_numpy()
            contamination_by_sample[batch] = float(rho[positions[0]])
            feedback.info(f"SoupX | {batch} | estimated ambient fraction {contamination_by_sample[batch]:.1%}")
            del raw, library

    corrected = sparse.vstack(blocks, format="csr")[np.argsort(order)]
    adata.layers[backup_layer] = matrix.copy()
    adata.X = corrected
    if counts_layer is not None:
        adata.layers[counts_layer] = corrected.copy()
    adata.obs["soupx_contamination"] = rho
    adata.uns["ambient_correction"] = {
        "method": "SoupX",
        "backend": "soupx-python",
        "version": version("soupx-python"),
        "batch_key": batch_key,
        "contamination_by_sample": contamination_by_sample,
    }
    sync_obs(data, mod)
    return data


def _soupx_library(
    data,
    raw,
    *,
    cluster_key,
    mod="gex",
    layer="counts",
    raw_layer=None,
    backend="python",
    contamination=None,
    key_added="soupx_counts",
    random_state=0,
    estimate_kwargs=None,
    adjust_kwargs=None,
):
    """Correct one library with NiRuff's soupx-python (imported as soupx).

    Supply unfiltered droplets and provisional cluster labels. Features are
    aligned by name; raw must contain every filtered cell and gene. Corrected
    counts go into a layer. Call separately for each capture library.
    """
    if backend != "python":
        raise ValueError("SoupX uses soupx-python; remove backend='r' from this call")
    adata = modality(data, mod)
    raw = modality(raw, mod)
    matrix = counts(adata, layer)
    raw_matrix = counts(raw, raw_layer)
    if (
        not adata.var_names.isin(raw.var_names).all()
        or not adata.obs_names.isin(raw.obs_names).all()
    ):
        raise ValueError("Raw droplets must contain all filtered cell and feature identifiers")
    if contamination is not None and not 0 <= contamination <= 1:
        raise ValueError("contamination must be between zero and one")
    groups = _labels(adata, cluster_key)
    raw_matrix = raw_matrix[:, raw.var_names.get_indexer(adata.var_names)]
    estimate_kwargs, adjust_kwargs = dict(estimate_kwargs or {}), dict(adjust_kwargs or {})
    if "sc" in estimate_kwargs or "sc" in adjust_kwargs:
        raise ValueError("SoupX options cannot override the input channel 'sc'")
    if "round_to_int" in adjust_kwargs:
        if "roundToInt" in adjust_kwargs:
            raise ValueError("Specify only one of roundToInt and round_to_int")
        adjust_kwargs["roundToInt"] = adjust_kwargs.pop("round_to_int")
    soup = dependency("soupx", "ambient")
    channel = soup.SoupChannel(
        sparse.csr_matrix(raw_matrix.T),
        sparse.csr_matrix(matrix.T),
        gene_names=adata.var_names.tolist(),
    )
    if not channel.soupProfile["counts"].sum():
        raise ValueError("SoupX found no background droplets in its default 0 < UMI < 100 range")
    channel.setClusters(groups)
    if contamination is None:
        soup.autoEstCont(channel, **{"verbose": False, **estimate_kwargs})
    else:
        channel.set_contamination_fraction(contamination)
    corrected = soup.adjustCounts(
        channel, **{"roundToInt": True, "seed": random_state, "verbose": 0, **adjust_kwargs}
    ).T
    rho = np.asarray(channel.metaData["rho"], dtype=float)
    _output(adata, corrected, key_added)
    adata.obs["soupx_contamination"] = rho
    record(
        adata, key_added,
        {"layer": layer, "cluster_key": cluster_key, "random_state": random_state},
        backend="soupx-python",
    )
    sync_obs(data, mod)
    return data


def decontX(
    data, *, mod="gex", layer="counts", batch_key=None, cluster_key=None,
    key_added="decontx_counts", random_state=12345, round_counts=False, **kwargs,
):
    """Estimate ambient RNA from filtered UMI counts with Bioconductor decontX.

    Use layer=None for counts in X and batch_key for independent captures.
    Corrected counts are saved to layers[key_added] and per-cell estimates to
    obs["decontx_contamination"]. Set round_counts=True for integer-only tools.
    Additional model arguments (e.g. maxIter) are passed to decontX.
    """
    adata = modality(data, mod)
    _groups(adata, batch_key)
    if not isinstance(key_added, str) or not key_added or key_added in {"counts", "raw_counts", layer}:
        raise ValueError("Use a separate key_added for decontX-corrected counts")
    reserved = {"x", "assayName", "batch", "z", "seed", "background", "bgBatch", "bgAssayName"}
    if reserved.intersection(kwargs):
        raise ValueError("Use the decontX adapter's explicit counts, batch, cluster and seed options")
    matrix = counts(adata, layer)
    if (np.asarray(matrix.sum(axis=1)).ravel() == 0).any():
        raise ValueError("Filter out cells with zero total UMI before running decontX")
    batches = None if batch_key is None else _labels(adata, batch_key)
    clusters = None if cluster_key is None else _labels(adata, cluster_key)
    kwargs.setdefault("verbose", feedback.info_enabled())
    result = r._call(
        """function(x, cells, genes, batches, clusters, seed, round_counts, options) {
        dimnames(x) <- list(genes, cells)
        sce <- SingleCellExperiment::SingleCellExperiment(list(counts=x))
        sce <- do.call(decontX::decontX, c(list(x=sce, batch=batches, z=clusters, seed=seed),
                                         options))
        corrected <- decontX::decontXcounts(sce)
        if (round_counts) corrected <- round(corrected)
        list(counts=corrected, cells=colnames(sce), genes=rownames(sce),
             contamination=as.numeric(sce$decontX_contamination),
             version=as.character(utils::packageVersion("decontX")))
        }""",
        packages=["decontX", "SingleCellExperiment"],
        x=sparse.csc_matrix(matrix.T), cells=adata.obs_names, genes=adata.var_names,
        batches=batches, clusters=clusters, seed=random_state, round_counts=round_counts,
        options=kwargs,
    )
    cells, genes = pd.Index(result["cells"]), pd.Index(result["genes"])
    if (len(cells) != adata.n_obs or len(genes) != adata.n_vars
            or not cells.is_unique or not genes.is_unique):
        raise ValueError("decontX returned invalid cell or gene identifiers")
    cell_order = cells.get_indexer(adata.obs_names)
    gene_order = genes.get_indexer(adata.var_names)
    if (cell_order < 0).any() or (gene_order < 0).any():
        raise ValueError("decontX returned cell or gene identifiers that do not match the input")
    corrected = sparse.csr_matrix(result["counts"].T)
    contamination = np.asarray(result["contamination"], dtype=float)
    if (corrected.shape != adata.shape or contamination.shape != (adata.n_obs,)
            or not np.isfinite(corrected.data).all() or (corrected.data < 0).any()
            or not np.isfinite(contamination).all()
            or ((contamination < 0) | (contamination > 1)).any()):
        raise ValueError("decontX returned invalid corrected counts or contamination estimates")
    if not cells.equals(adata.obs_names):
        corrected = corrected[cell_order, :]
    if not genes.equals(adata.var_names):
        corrected = corrected[:, gene_order]
    _output(adata, corrected, key_added)
    adata.obs["decontx_contamination"] = contamination[cell_order]
    record(adata, key_added, {
        "layer": layer, "batch_key": batch_key, "cluster_key": cluster_key,
        "random_state": random_state, "round_counts": round_counts,
    }, backend="R:decontX")
    adata.uns["cellscope"][key_added]["r_packages"] = {"decontX": str(result["version"][0])}
    sync_obs(data, mod)
    return data
