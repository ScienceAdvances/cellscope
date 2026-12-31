"""Analysis tools for expression and cell states."""

from ._abundance import milo, sccoda
from ._annotation import add_label, annotate, celltypist
from ._clustering import glmpca, leiden, pca, tsne, umap, workflow
from ._cnv import copykat, infercnv
from ._communication import communication, nichenet
from ._composition import cell_composition, composition_test
from ._detection import gene_detection
from ._diagnostics import (
    annotation_review,
    fate_probabilities,
    resolution_stability,
    trajectory_modules,
)
from ._differential import (
    de_methods,
    differential_expression,
    find_all_markers,
    find_markers,
    markers,
    pseudobulk_de,
)
from ._enrichment import (
    activity_de,
    consensus_activity,
    gsea,
    network,
    ora,
    score_gene_sets,
)
from ._evidence import (
    coda_results,
    communication_by_sample,
    communication_recurrence,
    effect_patterns,
    milo_results,
    regulon_summary,
)
from ._explore import cluster_transitions, dynamic_features, integration_metrics
from ._harmony import harmony
from ._integration import bbknn, reference_mapping, scanvi, scvi
from ._perturbation import mixscape, perturbation_distance
from ._phenotrack import PhenoTrackResult, phenotrack, phenotrack_aggregate
from ._pseudobulk import pseudobulk
from ._regulatory import grn, regulon_activity, scenic_regulons
from ._scoring import activity, aucell, score_genes
from ._summaries import annotation_confidence, de_summary, sample_expression
from ._trajectory import palantir, trajectory, velocity

__all__ = [
    "PhenoTrackResult",
    "activity",
    "activity_de",
    "add_label",
    "annotate",
    "annotation_confidence",
    "annotation_review",
    "aucell",
    "bbknn",
    "cell_composition",
    "celltypist",
    "cluster_transitions",
    "coda_results",
    "communication",
    "communication_by_sample",
    "communication_recurrence",
    "composition_test",
    "consensus_activity",
    "copykat",
    "de_methods",
    "de_summary",
    "deseq",
    "differential_expression",
    "dynamic_features",
    "effect_patterns",
    "fate_probabilities",
    "find_all_markers",
    "find_markers",
    "gene_detection",
    "get_rank_array",
    "glmpca",
    "grn",
    "gsea",
    "harmony",
    "infercnv",
    "integration_metrics",
    "leiden",
    "markers",
    "milo",
    "milo_results",
    "mixscape",
    "network",
    "nichenet",
    "ora",
    "palantir",
    "pca",
    "perturbation_distance",
    "phenotrack",
    "phenotrack_aggregate",
    "pseudobulk",
    "pseudobulk_de",
    "reference_mapping",
    "regulon_activity",
    "regulon_summary",
    "resolution_stability",
    "sample_expression",
    "scanvi",
    "sccoda",
    "scenic_regulons",
    "score_gene_sets",
    "score_genes",
    "scvi",
    "trajectory",
    "trajectory_modules",
    "tsne",
    "umap",
    "velocity",
    "workflow",
]


def __getattr__(name):
    if name in {"get_rank_array", "deseq"}:
        from .._logging import instrument_function
        from . import _legacy_de

        return instrument_function(getattr(_legacy_de, name), f"tl.{name}")
    raise AttributeError(name)
