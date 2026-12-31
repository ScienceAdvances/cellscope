"""Plotting namespace with explicit multi-format export and native returns."""

from ._comparisons import composition_effects, effect_heatmap, ma_plot, sample_plot, volcano
from ._detection import celltype_embedding, gene_abundance, gene_detection, gene_embedding
from ._diagnostics import (
    abundance,
    annotation_review,
    effect_dotplot,
    fate_map,
    integration_metrics,
    interaction_network,
    resolution_stability,
    trajectory_modules,
)
from ._enrichment import (
    activity_heatmap,
    enrichment,
    gsea,
    gsea_dotplot,
    gsea_ridge,
)
from ._explore import cluster_tree, communication, dynamic_heatmap, dynamic_plot, paga
from ._expression import feature_distribution, group_heatmap, split_embedding
from ._pca import pca_variance_ratio
from ._phenotrack import phenotrack
from ._phenotrack_ternary import phenotrack_ternary
from ._plots import cell_composition, dotplot, embedding, heatmap, qc
from ._qc_report import qc_report
from ._reference import cell_density, cell_dim, cell_stat, feature_cor, feature_stat
from ._reference_matrix import cell_cor_heatmap, feature_heatmap
from ._style import palette

__all__ = [
    "abundance",
    "activity_heatmap",
    "annotation_review",
    "auc_heatmap",
    "cell_composition",
    "cell_cor_heatmap",
    "cell_density",
    "cell_dim",
    "cell_ratio",
    "cell_stat",
    "celltype_embedding",
    "cluster_tree",
    "communication",
    "composition_effects",
    "dimplot",
    "dotplot",
    "dynamic_heatmap",
    "dynamic_plot",
    "effect_dotplot",
    "effect_heatmap",
    "embedding",
    "enrichment",
    "fate_map",
    "feature_cor",
    "feature_distribution",
    "feature_heatmap",
    "feature_stat",
    "gene_abundance",
    "gene_detection",
    "gene_embedding",
    "group_heatmap",
    "gsea",
    "gsea_dotplot",
    "gsea_ridge",
    "heatmap",
    "integration_metrics",
    "interaction_network",
    "ma_plot",
    "paga",
    "palette",
    "pca_variance_ratio",
    "phenotrack",
    "phenotrack_ternary",
    "plot_batch_effect",
    "plot_marker",
    "qc",
    "qc_report",
    "resolution_stability",
    "sample_plot",
    "score_heatmap",
    "split_embedding",
    "trajectory_modules",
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
