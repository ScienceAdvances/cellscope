from __future__ import annotations

from pathlib import Path

import pandas as pd

from .._core import dependency, modality, record, sync_obs


def annotate(data, mapping, *, reference_key="leiden", key_added="cell_type", mod="gex"):
    """Map clusters to labels; retain unannotated cells as missing labels."""
    adata = modality(data, mod)
    adata.obs[key_added] = adata.obs[reference_key].map(mapping).astype("category")
    sync_obs(data, mod)
    return data


def add_label(adata, annotation, reference_key, cell_type_key="CellType"):
    """Accept a DataFrame or TSV; retain the historical labeled-cell return value."""
    table = (
        pd.read_csv(annotation, sep="\t", dtype=str)
        if isinstance(annotation, (str, Path))
        else annotation.copy()
    )
    if reference_key not in table and "Cluster" in table:
        table = table.rename(columns={"Cluster": reference_key})
    table[reference_key] = table[reference_key].astype(str).str.split(",")
    table = table.explode(reference_key)
    if table[reference_key].duplicated().any():
        raise ValueError("Each cluster must have exactly one annotation")
    mapping = table.set_index(reference_key)[cell_type_key].to_dict()
    reference = adata.obs[reference_key].astype(str)
    adata.obs[cell_type_key] = reference.map(mapping).astype("category")
    return adata[adata.obs[cell_type_key].notna()].copy()


def celltypist(data, model, *, mod="gex", layer=None, key_added="celltypist", **kwargs):
    """Annotate log1p(10,000-normalized) RNA with an explicit local CellTypist model."""
    ct = dependency("celltypist", "annotation")
    adata = modality(data, mod)
    working = adata.copy()
    if layer is not None:
        working.X = working.layers[layer].copy()
    prediction = ct.annotate(working, model=model, **kwargs)
    for column in prediction.predicted_labels:
        adata.obs[f"{key_added}_{column}"] = prediction.predicted_labels[column].reindex(
            adata.obs_names
        )
    adata.obsm[f"{key_added}_probabilities"] = prediction.probability_matrix.reindex(
        adata.obs_names
    )
    record(adata, key_added, {"layer": layer}, backend="celltypist")
    sync_obs(data, mod)
    return prediction
