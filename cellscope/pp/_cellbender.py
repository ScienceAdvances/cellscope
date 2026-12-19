from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .. import _logging as feedback
from .._core import _groups, counts, modality, record, sync_obs
from ._cellbender_file import cellbender_file
from ._qc import _value


def cellbender(
    data, output_file=None, *, batch_key=None, raw_files=None, output_dir=None,
    layer=None, backup_layer="raw_counts", counts_layer="counts", reuse_outputs=False, device=None,
    **kwargs,
):
    """Correct merged AnnData.X per capture; preserve its cells/features/order.

    ``raw_files`` maps batch labels to unfiltered droplet H5 files. The merged
    AnnData may contain Cell Ranger filtered cells: empty droplets are obtained
    from those raw files, not invented from the filtered matrix. expected_cells
    and total_droplets in kwargs accept scalars or per-batch dictionaries.
    No matrix is changed until every batch succeeds and aligns. Original X is
    backed up once; do not overwrite an existing backup. Cell probabilities are
    annotated, not used for an implicit row deletion. Returns the same object.

    Passing file paths retains the legacy single-library interface.
    """
    if not hasattr(data, "obs") and not hasattr(data, "mod"):
        return cellbender_file(data, output_file, device=device, **kwargs)
    from .. import io
    from .._device import select_gpu

    legacy_cuda = kwargs.pop("use_cuda", None)
    kwargs["use_cuda"] = select_gpu("CellBender", device=device,
                                    legacy=legacy_cuda, kind="torch")
    adata = modality(data)
    if layer is not None:
        raise ValueError("This AnnData interface corrects X; assign the desired count matrix to X")
    matrix = counts(adata, None)
    if backup_layer in adata.layers or backup_layer == counts_layer:
        raise ValueError("Backup layer already exists or conflicts with counts_layer; never overwrite it")
    if batch_key is None or output_dir is None or not isinstance(raw_files, Mapping):
        raise ValueError("Supply batch_key, raw_files mapping, and output_dir")
    if output_file is not None:
        raise ValueError("Use output_dir for merged AnnData")
    groups = _groups(adata, batch_key)
    raw_files = {str(k): Path(v).resolve() for k, v in raw_files.items()}
    if not set(groups).issubset(raw_files) or any(not raw_files[k].is_file() for k in groups):
        raise ValueError("raw_files must supply an existing unfiltered file for every batch")
    ids_key = "gene_ids" if "gene_ids" in adata.var else "gene_id"
    if ids_key not in adata.var or adata.var[ids_key].isna().any():
        raise ValueError("Stable gene_ids or gene_id required for count alignment")
    gene_ids = pd.Index(adata.var[ids_key].astype(str))
    if not gene_ids.is_unique or "barcode" not in adata.obs or adata.obs.barcode.isna().any():
        raise ValueError("Unique gene IDs and original per-library barcode metadata required")
    if any(adata.obs.iloc[p]["barcode"].astype(str).duplicated().any() for p in groups.values()):
        raise ValueError("Duplicate barcodes within a batch; use capture library as batch_key")
    assembled, global_positions, probabilities, batch_records = [], [], [], []
    feedback.info(f"CellBender | {len(groups)} libraries | backup X -> {backup_layer}; correction -> X")
    for batch_number, (batch, positions) in enumerate(groups.items(), 1):
        with feedback.batch("CellBender", batch, batch_number, len(groups), cells=len(positions)):
            # Hashes avoid turning arbitrary metadata labels into unsafe path components.
            folder = Path(output_dir).resolve() / ("batch_" + hashlib.sha256(batch.encode()).hexdigest()[:12])
            folder.mkdir(parents=True, exist_ok=True)
            output = folder / "cellbender.h5"
            options = dict(kwargs)
            for key in ("expected_cells", "total_droplets"):
                if key in options:
                    options[key] = _value(options[key], batch)
                    if isinstance(options[key], np.integer):
                        options[key] = int(options[key])
            requested = {"expected_cells": None, "total_droplets": None, "epochs": 150,
                         "fpr": 0.01, "use_cuda": False, "n_threads": 8, "options": None}
            requested.update(options)
            feedback.progress(f"CellBender {batch} | validating raw-file SHA256")
            digest = hashlib.sha256()
            with raw_files[batch].open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            request = {"raw_file": str(raw_files[batch]), "raw_sha256": digest.hexdigest(),
                       "settings": requested}
            request_json = json.dumps(request, sort_keys=True, default=str)
            request_path = folder / "adata_request.json"
            if not output.exists():
                feedback.progress(f"CellBender {batch} | training/inference | epochs={options.get('epochs', 150)} | output={output}")
                cellbender_file(raw_files[batch], output, **options)
                request_path.write_text(request_json)
            elif not reuse_outputs:
                raise FileExistsError(f"{output}: explicitly set reuse_outputs=True to load")
            else:
                feedback.progress(f"CellBender {batch} | checking cached output provenance")
                manifest_path = output.with_suffix(".cellscope.json")
                manifest = json.loads(manifest_path.read_text())
                if manifest.get("status") != "complete" or manifest.get("input_file") != str(raw_files[batch]):
                    raise ValueError("Existing CellBender output lacks matching complete provenance")
                if not request_path.exists() or request_path.read_text() != request_json:
                    raise ValueError("Cached CellBender raw-data hash or scientific settings differ")
            feedback.progress(f"CellBender {batch} | loading corrected counts and aligning barcodes/gene IDs")
            corrected = io.read_cellbender(
                output, raw_file=raw_files[batch], library_id="alignment",
                min_cell_probability=None,
            )
            # The reader prefixes identifiers; match on original barcode within this batch.
            barcodes = pd.Index(adata.obs.iloc[positions]["barcode"].astype(str))
            if not barcodes.is_unique:
                raise ValueError(f"Duplicate original barcodes within {batch}")
            rows = pd.Index(corrected.obs["barcode"].astype(str)).get_indexer(barcodes)
            cols = pd.Index(corrected.var["gene_id"].astype(str)).get_indexer(gene_ids)
            if (rows < 0).any() or (cols < 0).any():
                raise ValueError(f"{batch}: output omits input cells/genes; increase total_droplets or check reference")
            observed = corrected.layers["raw_counts"][rows][:, cols]
            if (sparse.csr_matrix(matrix[positions]) != observed).nnz:
                raise ValueError(f"{batch}: original X differs from the specified raw file")
            assembled.append(corrected.X[rows][:, cols])
            feedback.debug(f"CellBender {batch} | aligned {len(rows):,} cells x {len(cols):,} genes")
            global_positions.extend(positions)
            probabilities.extend(corrected.obs.iloc[rows]["cell_probability"].to_numpy())
            batch_records.append({"batch": batch, "raw_file": str(raw_files[batch]), "output": str(output)})
    restore = np.argsort(global_positions)
    feedback.progress("CellBender | all batches aligned; backing up original X and committing corrected counts")
    corrected_matrix = sparse.vstack(assembled, format="csr")[restore]
    adata.layers[backup_layer] = matrix.copy()
    adata.X = corrected_matrix
    if counts_layer is not None:
        adata.layers[counts_layer] = corrected_matrix.copy()
    adata.obs["cellbender_cell_probability"] = np.asarray(probabilities)[restore]
    adata.obs["cellbender_is_cell"] = adata.obs["cellbender_cell_probability"].gt(0.5)
    record(adata, "cellbender", {
        "batch_key": batch_key, "backup_layer": backup_layer,
        "counts_layer": counts_layer or "", "batches": pd.DataFrame(batch_records),
        "row_filtering": False, "output_dir": str(Path(output_dir).resolve()),
    }, backend="cellbender")
    sync_obs(data)
    return data
