from __future__ import annotations

from .._core import _labels, counts, dependency, modality, record, sync_obs


def scvi(
    data,
    *,
    mod="gex",
    layer="counts",
    batch_key=None,
    key_added="X_scVI",
    model_kwargs=None,
    train_kwargs=None,
):
    backend = dependency("scvi", "integration")
    adata = modality(data, mod)
    counts(adata, layer)
    backend.model.SCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
    model = backend.model.SCVI(adata, **(model_kwargs or {}))
    model.train(**(train_kwargs or {}))
    adata.obsm[key_added] = model.get_latent_representation()
    record(adata, key_added, {"layer": layer, "batch_key": batch_key}, backend="scvi-tools")
    return model


def scanvi(
    data,
    *,
    labels_key="cell_type",
    unlabeled_category="Unknown",
    mod="gex",
    layer="counts",
    batch_key=None,
    model_kwargs=None,
    train_kwargs=None,
    key_added="predicted_cell_type",
):
    """Train semi-supervised scANVI; retain native model and label probabilities."""
    backend = dependency("scvi", "integration")
    adata = modality(data, mod)
    counts(adata, layer)
    if adata.obs[labels_key].isna().any():
        raise ValueError("Represent unlabeled cells with unlabeled_category, not missing values")
    backend.model.SCANVI.setup_anndata(
        adata, layer=layer, batch_key=batch_key, labels_key=labels_key
    )
    model = backend.model.SCANVI(
        adata, unlabeled_category=unlabeled_category, **(model_kwargs or {})
    )
    model.train(**(train_kwargs or {}))
    adata.obs[key_added] = model.predict()
    adata.obsm[f"{key_added}_probabilities"] = model.predict(soft=True)
    adata.obsm["X_scANVI"] = model.get_latent_representation()
    sync_obs(data, mod)
    record(
        adata,
        key_added,
        {"labels_key": labels_key, "unlabeled_category": unlabeled_category},
        backend="scvi-tools",
    )
    return model


def reference_mapping(
    data, reference_model, *, mod="gex", train_kwargs=None, key_added="X_reference"
):
    """Adapt a native scvi-tools model to query cells using its public scArches API."""
    adata = modality(data, mod)
    cls = type(reference_model)
    cls.prepare_query_anndata(adata, reference_model)
    model = cls.load_query_data(adata, reference_model)
    model.train(**(train_kwargs or {}))
    adata.obsm[key_added] = model.get_latent_representation()
    record(adata, key_added, {}, backend="scvi-tools")
    return model


def bbknn(data, *, batch_key, mod="gex", **kwargs):
    """Construct the Python BBKNN batch-balanced graph in the selected modality."""
    module = dependency("bbknn", "batch")
    adata = modality(data, mod)
    _labels(adata, batch_key)
    module.bbknn(adata, batch_key=batch_key, **kwargs)
    record(adata, "bbknn", {"batch_key": batch_key}, backend="bbknn")
    return data
