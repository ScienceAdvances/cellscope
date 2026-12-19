"""CopyKAT and infercnvpy adapters with persistent per-run output."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .. import _logging as feedback
from .. import _r as r
from .._core import _groups, counts, dependency, modality, record, sync_obs


def _output_dir(output_dir):
    folder = Path(output_dir).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f"Choose an empty CNV output directory: {folder}")
    return folder


def _checkpoint(adata, folder):
    partial = folder / ".result.partial.h5ad"
    try:
        adata.write_h5ad(partial)
        partial.replace(folder / "result.h5ad")
    finally:
        partial.unlink(missing_ok=True)


def _write_manifest(folder, manifest):
    with (folder / "run.json").open("x") as handle:
        json.dump(manifest, handle, indent=2, default=str)
        handle.write("\n")


def _run_copykat(matrix, genes, cells, normal_cells, folder, seed, options):
    result = r._call(
        """function(raw, genes, cells, normal, output, seed, options) {
        devices <- grDevices::dev.list()
        attached <- "package:copykat" %in% search()
        on.exit({
            for (device in setdiff(grDevices::dev.list(), devices)) grDevices::dev.off(device)
            if (!attached && "package:copykat" %in% search()) detach("package:copykat")
        })
        # CopyKAT 1.2.5 looks up its packaged reference tables on the search path.
        suppressPackageStartupMessages(library(copykat))
        set.seed(seed)
        dimnames(raw) <- list(genes, cells)
        result <- do.call(copykat::copykat, c(list(rawmat=as.matrix(raw), norm.cell.names=normal,
                          sam.name=file.path(output, "sample")), options))
        message("Saving CopyKAT RDS")
        saveRDS(result, file.path(output, "copykat_result.rds"))
        prediction <- result$prediction
        if (is.null(prediction)) return(list(cells=character(), calls=character()))
        list(cells=as.character(prediction$cell.names),
             calls=as.character(prediction$copykat.pred))
        }""",
        packages=["copykat"], log_file=folder / "console.log", raw=matrix,
        genes=genes, cells=cells, normal=normal_cells or [""], output=str(folder),
        seed=seed, options=options,
    )
    return pd.Series(result["calls"], index=result["cells"], dtype="string")


def copykat(
    data, *, output_dir, layer="counts", batch_key=None, gene_id_key=None,
    normal_cells=None, id_type="S", genome="hg20", n_cores=1,
    random_state=0, output_seg=False, mod="gex", **kwargs,
):
    """Call R CopyKAT through rpy2 and save its native results per capture.

    Pass additional options using their R names. Provide raw UMI counts and,
    optionally, normal cell barcodes. The returned object is annotated in obs.
    """
    adata = modality(data, mod)
    groups = _groups(adata, batch_key)
    matrix = counts(adata, layer)
    if sparse.issparse(matrix):
        matrix = sparse.csr_matrix(matrix)
    ids = adata.var_names if gene_id_key is None else adata.var[gene_id_key]
    if pd.isna(ids).any():
        raise ValueError("CopyKAT gene identifiers must be complete")
    genes = pd.Index(ids.astype(str))
    if not genes.is_unique or (genes.str.strip() == "").any():
        raise ValueError("CopyKAT gene identifiers must be unique and nonempty")
    if id_type not in {"S", "E"}:
        raise ValueError("id_type must be 'S' for symbols or 'E' for Ensembl IDs")
    if isinstance(normal_cells, str):
        normal_cells = [normal_cells]
    normal = adata.obs_names[:0] if normal_cells is None else pd.Index(normal_cells)
    if not normal.is_unique or not normal.isin(adata.obs_names).all():
        raise ValueError("normal_cells must contain unique input cell barcodes")
    if {"rawmat", "norm.cell.names", "id.type", "sam.name", "n.cores", "output.seg"} & kwargs.keys():
        raise ValueError("Use cellscope's explicit options for CopyKAT inputs and sample outputs")
    options = {"id.type": id_type, "genome": genome, "n.cores": n_cores,
               "output.seg": "TRUE" if output_seg else "FALSE", **kwargs}
    calls = pd.Series("not.defined", index=adata.obs_names, dtype="string")
    r_version = r.require_packages(["copykat"])["copykat"]
    folder = _output_dir(output_dir)
    manifest = {"backend": "R:copykat", "version": r_version, "layer": layer,
                "batch_key": batch_key, "gene_id_key": gene_id_key,
                "random_state": random_state, "options": options,
                "captures": {f"capture_{i:03}": label for i, label in enumerate(groups, 1)}}
    _write_manifest(folder, manifest)
    for i, (label, positions) in enumerate(groups.items(), 1):
        capture = folder / f"capture_{i:03}"
        capture.mkdir()
        cells = adata.obs_names[positions]
        # R CopyKAT can use syntactic names internally. A reversible mapping
        # keeps sample-qualified barcodes stable in both Python and R.
        mapped = pd.Series([f"cell{j}" for j in range(1, len(cells) + 1)], index=cells)
        reference = cells.isin(normal)
        pd.DataFrame({"copykat_id": mapped, "normal_reference": reference}).to_csv(
            capture / "cell_ids.tsv", sep="\t", index_label="barcode"
        )
        with feedback.batch("CopyKAT", label, i, len(groups), cells=len(cells)):
            feedback.progress("CopyKAT | transferring counts to R", live=True)
            prediction = _run_copykat(matrix[positions].T, list(genes),
                                      mapped.tolist(), mapped[reference].tolist(),
                                      capture, random_state, options)
            if not prediction.index.is_unique or not prediction.index.isin(mapped).all():
                raise ValueError("CopyKAT returned unrecognized or duplicate cell identifiers")
            aligned = prediction.reindex(mapped).fillna("not.defined")
            calls.loc[cells] = aligned.to_numpy()
            calls.loc[cells].to_csv(capture / "cells.tsv", sep="\t", index_label="barcode",
                                    header=["copykat_prediction"])
    adata.obs["copykat_prediction"] = pd.Categorical(calls)
    pd.DataFrame({"capture": "all" if batch_key is None else adata.obs[batch_key],
                  "copykat_prediction": calls}).to_csv(folder / "cells.tsv", sep="\t", index_label="barcode")
    record(adata, "copykat", {"output_dir": str(folder), "layer": layer,
           "batch_key": batch_key, "genome": genome, "random_state": random_state}, backend="R:copykat")
    adata.uns["cellscope"]["copykat"]["r_packages"] = {"copykat": r_version}
    sync_obs(data, mod)
    _checkpoint(adata, folder)
    return data


def infercnv(
    data, *, output_dir, reference_key=None, reference_cat=None, groupby=None,
    layer=None, key_added="cnv", mod="gex", **kwargs,
):
    """Run infercnvpy with log-normalized expression and gene coordinates.

    Save a reusable CNV matrix and result.h5ad before rendering the heatmap.
    With groupby=None, the heatmap contains all cells in a single group.
    """
    adata = modality(data, mod)
    _groups(adata, None)
    coordinate_columns = ["chromosome", "start", "end"]
    missing = set(coordinate_columns).difference(adata.var.columns)
    if missing:
        raise ValueError(f"Add genomic positions to adata.var first: {sorted(missing)}")
    for key in (reference_key, groupby):
        if key is not None and (key not in adata.obs or adata.obs[key].isna().any()):
            raise ValueError(f"Nonmissing observation metadata required: {key}")
    if isinstance(reference_cat, str):
        reference_cat = [reference_cat]
    if reference_cat is not None and reference_key is None:
        raise ValueError("reference_cat requires reference_key")
    if kwargs.pop("inplace", True) is not True:
        raise ValueError("infercnv saves results in AnnData; inplace must be True")
    backend = dependency("infercnvpy", "infercnv")
    folder = _output_dir(output_dir)
    _write_manifest(folder, {
        "backend": "infercnvpy", "version": version("infercnvpy"), "layer": layer,
        "reference_key": reference_key, "reference_cat": reference_cat,
        "groupby": groupby, "key_added": key_added, "options": kwargs,
    })
    backend.tl.infercnv(adata, reference_key=reference_key, reference_cat=reference_cat,
                       layer=layer, key_added=key_added, inplace=True, **kwargs)
    embedding = f"X_{key_added}"
    cnv = sparse.csr_matrix(adata.obsm[embedding])
    sparse.save_npz(folder / "cnv_matrix.npz", cnv)
    burden_key = f"{key_added}_burden"
    adata.obs[burden_key] = np.asarray(abs(cnv).mean(axis=1)).ravel()
    cell_columns = list(dict.fromkeys(key for key in (reference_key, groupby, burden_key) if key is not None))
    cells = adata.obs[cell_columns]
    cells.to_csv(folder / "cells.tsv", sep="\t", index_label="barcode")
    pd.Series(adata.uns[key_added]["chr_pos"], name="start_column").to_csv(
        folder / "chromosome_offsets.tsv", sep="\t", index_label="chromosome"
    )
    adata.var[coordinate_columns].to_csv(folder / "gene_positions.tsv", sep="\t", index_label="gene")
    record(adata, key_added, {"output_dir": str(folder), "layer": layer,
           "reference_key": reference_key, "groupby": groupby}, backend="infercnvpy")
    _checkpoint(adata, folder)

    from ..pl._cnv import _save_chromosome_heatmap

    _save_chromosome_heatmap(adata, cnv, backend, folder, groupby=groupby, key_added=key_added)
    return data
