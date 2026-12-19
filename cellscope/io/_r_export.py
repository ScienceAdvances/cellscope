"""Portable sparse data exchange with independently runnable R workflows."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io as sio
from scipy import sparse

from .. import __version__
from .._core import counts, modality


def _metadata(frame):
    if frame.columns.has_duplicates or any(not isinstance(k, str) for k in frame.columns):
        raise ValueError("Metadata columns must have unique string names")
    result = {}
    for key in frame:
        s = frame[key]
        if isinstance(s.dtype, pd.CategoricalDtype):
            result[key] = {
                "kind": "category",
                "values": s.cat.codes.tolist(),
                "levels": [str(x) for x in s.cat.categories],
                "ordered": s.cat.ordered,
            }
            if len(set(result[key]["levels"])) != len(result[key]["levels"]):
                raise ValueError(f"Category labels collide after conversion to strings: {key}")
        elif pd.api.types.is_bool_dtype(s):
            result[key] = {
                "kind": "logical",
                "values": [None if pd.isna(x) else bool(x) for x in s],
            }
        elif pd.api.types.is_numeric_dtype(s):
            vals = [None if pd.isna(x) else float(x) for x in s]
            if any(x is not None and not np.isfinite(x) for x in vals):
                raise ValueError(f"Nonfinite metadata values in {key}")
            result[key] = {"kind": "numeric", "values": vals}
        else:
            result[key] = {
                "kind": "character",
                "values": [None if pd.isna(x) else str(x) for x in s],
            }
    return {"index": list(map(str, frame.index)), "columns": result}


def _sha(path):
    with path.open("rb") as stream:
        return (
            hashlib.file_digest(stream, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else _sha_old(stream)
        )


def _sha_old(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def export_r_bundle(
    data,
    path,
    *,
    counts_layer="counts",
    logcounts_layer=None,
    target_sum=1e4,
    reductions=("X_pca", "X_umap"),
    mod="gex",
):
    """Export sparse genes-by-cells matrices, typed metadata and R scripts.

    Derive log1p library-size-normalized counts unless logcounts_layer is given.
    Explicit logcounts must contain nonnegative finite, unscaled expression.
    The destination must not exist. Python needs no R installation.
    """
    adata = modality(data, mod)
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError("Export requires nonempty expression data")
    if not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError("target_sum must be positive and finite")
    ids = [adata.obs_names.astype(str), adata.var_names.astype(str)]
    if any(not x.is_unique or x.isna().any() or (x == "").any() for x in ids):
        raise ValueError("Cell and gene identifiers must be nonempty unique strings")
    raw = sparse.csr_matrix(counts(adata, counts_layer), dtype=np.float64).copy()
    raw.sum_duplicates()
    totals = np.asarray(raw.sum(axis=1)).ravel()
    if (totals <= 0).any():
        raise ValueError("Remove cells with zero library size before R export")
    if logcounts_layer is None:
        log = raw.multiply((target_sum / totals)[:, None]).tocsr()
        log.data = np.log1p(log.data)
    else:
        log = sparse.csr_matrix(adata.layers[logcounts_layer], dtype=np.float64).copy()
        log.sum_duplicates()
        if not np.isfinite(log.data).all() or (log.data < 0).any():
            raise ValueError("logcounts must contain finite nonnegative unscaled expression")
    obs, var = _metadata(adata.obs), _metadata(adata.var)
    coords = {}
    for key in reductions:
        if key not in adata.obsm:
            continue
        array = np.asarray(adata.obsm[key])
        if array.ndim != 2 or array.shape[0] != adata.n_obs or not np.isfinite(array).all():
            raise ValueError(f"Invalid reduction: {key}")
        coords[key] = array
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".cellscope-", dir=path.parent))
    try:
        sio.mmwrite(temp / "counts.mtx", raw.T, symmetry="general")
        sio.mmwrite(temp / "logcounts.mtx", log.T, symmetry="general")
        for name, payload in (("obs", obs), ("var", var)):
            (temp / f"{name}.json").write_text(
                json.dumps(payload, ensure_ascii=False, allow_nan=False)
            )
        rd = {}
        for i, (key, array) in enumerate(coords.items()):
            filename = f"reduction_{i}.tsv"
            np.savetxt(temp / filename, array, delimiter="\t")
            rd[key] = filename
        resources = files("cellscope.io").joinpath("r_templates")
        for item in resources.iterdir():
            if item.name.endswith(".R"):
                (temp / item.name).write_text(item.read_text())
        manifest = {
            "schema_version": 1,
            "cellscope_version": __version__,
            "n_cells": adata.n_obs,
            "n_genes": adata.n_vars,
            "counts_layer": counts_layer,
            "logcounts_layer": logcounts_layer,
            "normalization": "provided" if logcounts_layer else "log1p_library_size",
            "target_sum": target_sum,
            "reductions": rd,
            "checksums": {p.name: _sha(p) for p in temp.iterdir() if p.is_file()},
        }
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2))
        temp.rename(path)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return path


def _write_object(data, path, kind, **kwargs):
    from .. import _r

    path = Path(path).absolute()
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cellscope-") as tmp:
        bundle = export_r_bundle(data, Path(tmp) / "input", **kwargs)
        code = """function(folder, output, kind) {
        env <- new.env(parent=globalenv())
        sys.source(file.path(folder, "load_bundle.R"), envir=env)
        obj <- if (kind == "sce") env$load_bundle(folder) else env$bundle_seurat(folder)
        tmp <- tempfile(tmpdir=dirname(output))
        on.exit(unlink(tmp), add=TRUE)
        saveRDS(obj, tmp)
        if (file.exists(output) || !file.rename(tmp, output)) stop("Could not save output")
        output
        }"""
        _r._call(
            code,
            packages=["SingleCellExperiment", "jsonlite", "Matrix"]
            + (["SeuratObject"] if kind == "seurat" else []),
            folder=str(bundle),
            output=str(path),
            kind=kind,
        )
    return path


def write_sce(data, path, **kwargs):
    """Write SCE RDS with counts, logcounts, metadata and reduced dimensions."""
    return _write_object(data, path, "sce", **kwargs)


def write_seurat(data, path, **kwargs):
    """Write Seurat RDS with RNA counts/data and existing PCA/UMAP reductions."""
    return _write_object(data, path, "seurat", **kwargs)


def read_r_results(
    data,
    path,
    *,
    cell_id="cell_id",
    columns=None,
    key_added="r_results",
    allow_partial=False,
    mod="gex",
):
    """Align a per-cell CSV/TSV result by ID and store a table in uns.

    Strict matching is default. Partial mode permits missing input cells but
    rejects foreign IDs. No existing obs columns are overwritten.
    """
    adata = modality(data, mod)
    path = Path(path)
    table = pd.read_csv(
        path,
        sep="\t" if path.suffix.lower() in {".tsv", ".txt"} else ",",
        dtype={cell_id: str},
        keep_default_na=False,
    )
    if cell_id not in table or table[cell_id].duplicated().any() or table[cell_id].eq("").any():
        raise ValueError("Result cell IDs must be present, nonempty and unique")
    table = table.set_index(cell_id)
    unknown = table.index.difference(adata.obs_names)
    missing = adata.obs_names.difference(table.index)
    if len(unknown) or (len(missing) and not allow_partial):
        raise ValueError(f"Cell ID mismatch: {len(unknown)} unknown, {len(missing)} missing")
    if columns is not None:
        table = table.loc[:, list(columns)]
    # Preserve literal labels such as NA while converting numeric result columns.
    for col in table:
        try:
            table[col] = pd.to_numeric(table[col].replace("", np.nan))
        except (ValueError, TypeError):
            pass
    aligned = table.reindex(adata.obs_names)
    adata.uns.setdefault("cellscope", {})[key_added] = {
        "table": aligned.copy(),
        "source": str(path),
        "missing_cells": len(missing),
    }
    return aligned
