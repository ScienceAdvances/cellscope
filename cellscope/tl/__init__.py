"""Analysis tools for expression and cell states."""

from ._abundance import milo, sccoda
from ._annotation import add_label, annotate, celltypist
from ._clustering import glmpca, leiden, pca, tsne, umap, workflow
from ._cnv import copykat, infercnv
from ._communication import communication, nichenet
from ._composition import cell_composition, composition_test
from ._detection import gene_detection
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
from ._harmony import harmony
from ._integration import bbknn, reference_mapping, scanvi, scvi
from ._perturbation import mixscape, perturbation_distance
from ._phenotrack import PhenoTrackResult, phenotrack, phenotrack_aggregate
from ._pseudobulk import pseudobulk
from ._regulatory import grn, regulon_activity, scenic_regulons
from ._scoring import activity, aucell, score_genes
from ._trajectory import palantir, slingshot, tradeseq, trajectory, velocity

__all__ = [
    "PhenoTrackResult",
    "activity",
    "activity_de",
    "add_label",
    "annotate",
    "aucell",
    "bbknn",
    "cell_composition",
    "celltypist",
    "communication",
    "composition_test",
    "consensus_activity",
    "copykat",
    "de_methods",
    "deseq",
    "differential_expression",
    "find_all_markers",
    "find_markers",
    "gene_detection",
    "get_rank_array",
    "glmpca",
    "grn",
    "gsea",
    "harmony",
    "infercnv",
    "leiden",
    "markers",
    "milo",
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
    "scanvi",
    "sccoda",
    "scenic_regulons",
    "score_gene_sets",
    "score_genes",
    "scvi",
    "slingshot",
    "tradeseq",
    "trajectory",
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
