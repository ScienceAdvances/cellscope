"""Data exchange, result extraction and runtime diagnostics."""

from .._device import device_info
from .._logging import configure as configure_logging
from .._r import RObject, backend_status, from_sce, require_packages, to_sce
from ._datasets import toy_rna
from ._loupe import write_cloupe
from ._native import (
    concat,
    create_mudata,
    read_10x,
    read_cellbender,
    read_h5ad,
    read_h5mu,
    set_cell_ids,
    write,
)
from ._r_export import export_r_bundle, read_r_results, write_sce, write_seurat
from ._results import de_df, markers_df, obs_df, read_json, result, to_bulkscope
from ._seurat import read_seurat_rds

__all__ = [
    "RObject",
    "backend_status",
    "concat",
    "configure_logging",
    "create_mudata",
    "de_df",
    "device_info",
    "export_r_bundle",
    "from_sce",
    "markers_df",
    "obs_df",
    "read_10x",
    "read_cellbender",
    "read_h5ad",
    "read_h5mu",
    "read_json",
    "read_r_results",
    "read_seurat_rds",
    "require_packages",
    "result",
    "set_cell_ids",
    "to_sce",
    "toy_rna",
    "to_bulkscope",
    "write",
    "write_cloupe",
    "write_sce",
    "write_seurat",
]
