from __future__ import annotations

from .._core import _labels, dependency, modality, record, sync_obs


def mixscape(
    data,
    *,
    perturbation_key,
    target_key,
    control,
    mod="gex",
    split_by=None,
    signature_kwargs=None,
    model_kwargs=None,
):
    """Infer perturbation signatures and classify successful knockouts with Pertpy."""
    pt = dependency("pertpy", "perturbation")
    adata = modality(data, mod)
    _labels(adata, perturbation_key)
    _labels(adata, target_key)
    model = pt.tl.Mixscape()
    model.perturbation_signature(
        adata,
        pert_key=perturbation_key,
        control=control,
        split_by=split_by,
        **(signature_kwargs or {}),
    )
    model.mixscape(
        adata,
        pert_key=target_key,
        control=control,
        layer="X_pert",
        split_by=split_by,
        **(model_kwargs or {}),
    )
    record(
        adata,
        "mixscape",
        {
            "perturbation_key": perturbation_key,
            "target_key": target_key,
            "control": control,
            "split_by": split_by,
        },
        backend="pertpy",
    )
    sync_obs(data, mod)
    return model


def perturbation_distance(
    data,
    *,
    groupby,
    control,
    mod="gex",
    use_rep="X_pca",
    metric="edistance",
    n_perms=None,
    **kwargs,
):
    """Compare perturbations to controls with Pertpy distances or permutation tests."""
    pt = dependency("pertpy", "perturbation")
    adata = modality(data, mod)
    _labels(adata, groupby)
    if n_perms is None:
        model = pt.tl.Distance(metric, obsm_key=use_rep)
        table = model.onesided_distances(adata, groupby=groupby, selected_group=control, **kwargs)
    else:
        model = pt.tl.DistanceTest(metric, n_perms=n_perms, obsm_key=use_rep)
        table = model(adata, groupby=groupby, contrast=control, **kwargs)
    return table, model
