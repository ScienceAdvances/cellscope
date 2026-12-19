from __future__ import annotations

from .._core import _labels, dependency, modality, record


def milo(
    data,
    *,
    sample_key,
    design,
    mod="gex",
    prop=0.1,
    neighbors_kwargs=None,
    da_kwargs=None,
    graph_kwargs=None,
):
    """Run Pertpy Milo using Python PyDESeq2 by default; return MuData and native model."""
    import scanpy as sc

    pt = dependency("pertpy", "composition")
    adata = modality(data, mod)
    _labels(adata, sample_key)
    model = pt.tl.Milo()
    working = model.load(adata.copy())
    sc.pp.neighbors(working.mod["rna"], **(neighbors_kwargs or {}))
    neighbor_key = (neighbors_kwargs or {}).get("key_added")
    model.make_nhoods(working.mod["rna"], prop=prop, neighbors_key=neighbor_key)
    working = model.count_nhoods(working, sample_col=sample_key)
    model.da_nhoods(working, design=design, **{"solver": "pydeseq2", **(da_kwargs or {})})
    basis = (
        "X_umap"
        if "X_umap" in working.mod["rna"].obsm
        else working.mod["rna"].uns[neighbor_key or "neighbors"]["params"].get("use_rep", "X_pca")
    )
    model.build_nhood_graph(working, **{"basis": basis, **(graph_kwargs or {})})
    record(
        working,
        "milo",
        {"sample_key": sample_key, "design": design, "prop": prop},
        backend="pertpy",
    )
    return working, model


def sccoda(
    data,
    *,
    sample_key,
    cell_type_key,
    formula,
    covariate_keys,
    reference_cell_type="automatic",
    mod="gex",
    tree_levels=None,
    prepare_kwargs=None,
    sampling_kwargs=None,
    random_state=0,
):
    """Fit scCODA or tree-aware tascCODA using Pertpy's Python/JAX implementation.

    Each sample covariate must be constant within that biological sample.
    Returns sample-level MuData and the native model for posterior diagnostics.
    """
    pt = dependency("pertpy", "composition")
    adata = modality(data, mod)
    for key in (sample_key, cell_type_key, *covariate_keys):
        _labels(adata, key)
    for key in covariate_keys:
        if adata.obs.groupby(sample_key, observed=True)[key].nunique().gt(1).any():
            raise ValueError(f"Covariate {key!r} must be constant within each sample")
    if adata.obs[sample_key].nunique() < 3:
        raise ValueError("Composition inference requires biological sample replication")
    model = pt.tl.Sccoda() if tree_levels is None else pt.tl.Tasccoda()
    options = (
        {} if tree_levels is None else {"levels_orig": list(tree_levels), "add_level_name": True}
    )
    working = model.load(
        adata.copy(),
        type="cell_level",
        cell_type_identifier=cell_type_key,
        sample_identifier=sample_key,
        covariate_obs=list(covariate_keys),
        **options,
    )
    prepared = model.prepare(
        working,
        modality_key="coda",
        formula=formula,
        reference_cell_type=reference_cell_type,
        **(prepare_kwargs or {}),
    )
    if prepared is not None:
        working = prepared
    model.run_nuts(working, modality_key="coda", rng_key=random_state, **(sampling_kwargs or {}))
    record(
        working,
        "sccoda",
        {
            "sample_key": sample_key,
            "formula": formula,
            "tree": tree_levels is not None,
            "random_state": random_state,
        },
        backend="pertpy",
    )
    return working, model
