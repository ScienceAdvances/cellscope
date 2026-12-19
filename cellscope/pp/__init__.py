"""Preprocessing and quality control."""

from ._ambient import decontX, soupx
from ._cellbender import cellbender
from ._cellbender_file import cellbender_file
from ._doublets import doublets, scDblFinder, scdblfinder
from ._features import deviance_features, highly_variable_genes, pearson_hvg
from ._neighbors import neighbors
from ._normalization import normalize, pearson_residuals, scran, sctransform
from ._qc import filter_cells, filter_qc, mad_outliers, qc, subset

__all__ = [
    "cellbender",
    "cellbender_file",
    "decontX",
    "deviance_features",
    "doublets",
    "fastqc",
    "filter_cells",
    "filter_qc",
    "flag_gene_family",
    "highly_variable_genes",
    "mad_filter",
    "mad_outliers",
    "neighbors",
    "normalise",
    "normalize",
    "pearson_hvg",
    "pearson_residuals",
    "qc",
    "scDblFinder",
    "scdblfinder",
    "scran",
    "sctransform",
    "soupx",
    "subset",
]


def __getattr__(name):
    if name == "normalise":
        from .._logging import instrument_function
        from ._legacy_normalization import normalise

        return instrument_function(normalise, "pp.normalise")
    if name in {"flag_gene_family", "fastqc", "mad_filter"}:
        from .._logging import instrument_function
        from . import _legacy_qc

        return instrument_function(getattr(_legacy_qc, name), f"pp.{name}")
    raise AttributeError(name)
