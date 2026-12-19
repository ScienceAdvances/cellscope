from __future__ import annotations

import pandas as pd

from .. import _r as r
from .._core import _labels, dependency, modality, record


def communication(
    data,
    *,
    groupby,
    mod="gex",
    method="rank_aggregate",
    layer=None,
    key_added="liana_res",
    **kwargs,
):
    """Infer ligand-receptor communication using LIANA's Python implementations.

    method="cellchat" selects LIANA scoring, not the full R CellChat workflow.
    Export an R bundle to run the separate CellChat template.
    """
    li = dependency("liana", "communication")
    if method not in {
        "rank_aggregate",
        "cellphonedb",
        "connectome",
        "natmi",
        "logfc",
        "singlecellsignalr",
        "cellchat",
        "geometric_mean",
    }:
        raise ValueError("Unsupported LIANA method")
    adata = modality(data, mod)
    _labels(adata, groupby)
    getattr(li.mt, method)(
        adata,
        groupby=groupby,
        layer=layer,
        use_raw=False,
        key_added=key_added,
        inplace=True,
        **kwargs,
    )
    record(
        adata, key_added, {"groupby": groupby, "layer": layer, "method": method, "implementation": "liana"}, backend="liana"
    )
    return adata.uns[key_added]


def nichenet(
    geneset, background, potential_ligands, ligand_target_matrix, *, backend="python", **kwargs
):
    """Predict NicheNet ligand activities with an explicit named gene-by-ligand prior.

    The caller derives the receiver gene set from sample-level differential
    expression and selects expressed sender ligands/receiver receptors.
    """
    if not isinstance(ligand_target_matrix, pd.DataFrame):
        raise TypeError("ligand_target_matrix must be a genes-by-ligands DataFrame")
    geneset, background, ligands = list(geneset), list(background), list(potential_ligands)
    if not geneset or not set(geneset).issubset(background):
        raise ValueError("geneset must be a nonempty subset of the expressed background")
    if not ligands or not set(ligands).issubset(ligand_target_matrix.columns):
        raise ValueError("All potential ligands must occur in the ligand-target prior")
    if not set(background).issubset(ligand_target_matrix.index):
        raise ValueError("All background genes must occur in the ligand-target prior")
    if backend == "python":
        if kwargs:
            raise ValueError("nichenetpy does not accept additional activity options")
        module = dependency("nichenetpy.prediction", "communication")
        predictor = module.LigandActivityPredictor(
            ligand_target_matrix.to_numpy(),
            list(ligand_target_matrix.index),
            list(ligand_target_matrix.columns),
        )
        activities = predictor.predict_ligand_activities(geneset, background, ligands)
        return (
            pd.DataFrame.from_dict(activities, orient="index").rename_axis("ligand").reset_index()
        )
    if backend != "r":
        raise ValueError("backend must be 'python' or 'r'")
    return r._call(
        """function(genes, background, ligands, prior, options) {
        as.data.frame(do.call(nichenetr::predict_ligand_activities,
            c(list(geneset=genes, background_expressed_genes=background,
                   ligand_target_matrix=as.matrix(prior), potential_ligands=ligands), options)))
    }""",
        packages=["nichenetr"],
        genes=geneset,
        background=background,
        ligands=ligands,
        prior=ligand_target_matrix,
        options=kwargs,
    )
