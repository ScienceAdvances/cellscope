"""Plotting namespace with explicit multi-format export and native returns."""

from ._detection import celltype_embedding, gene_abundance, gene_detection, gene_embedding
from ._pca import pca_variance_ratio
from ._phenotrack import phenotrack
from ._phenotrack_ternary import phenotrack_ternary
from ._plots import cell_composition, dotplot, embedding, heatmap, qc, volcano

__all__ = [
    "auc_heatmap",
    "cell_composition",
    "cell_ratio",
    "celltype_embedding",
    "dimplot",
    "dotplot",
    "embedding",
    "gene_abundance",
    "gene_detection",
    "gene_embedding",
    "heatmap",
    "pca_variance_ratio",
    "phenotrack",
    "phenotrack_ternary",
    "plot_batch_effect",
    "plot_marker",
    "qc",
    "score_heatmap",
    "volcano",
]


def __getattr__(name):
    from .._logging import instrument_function

    if name in {"plot_marker", "auc_heatmap", "score_heatmap"}:
        from . import _annotation

        return instrument_function(getattr(_annotation, name), f"pl.{name}")
    if name in {"dimplot", "plot_batch_effect"}:
        from . import _embedding

        return instrument_function(getattr(_embedding, name), f"pl.{name}")
    if name == "cell_ratio":
        from ._stat import cell_ratio

        return instrument_function(cell_ratio, "pl.cell_ratio")
    raise AttributeError(name)
