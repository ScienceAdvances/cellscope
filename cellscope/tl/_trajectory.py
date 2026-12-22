from __future__ import annotations

from .._core import counts, dependency, modality, record, sync_obs


def trajectory(data, *, mod="gex", groupby="leiden", root=None, key_added="dpt_pseudotime"):
    """Compute PAGA; optionally run diffusion pseudotime from a named root cell."""
    import scanpy as sc

    adata = modality(data, mod)
    sc.tl.paga(adata, groups=groupby)
    if root is not None:
        if root not in adata.obs_names:
            raise KeyError(root)
        adata.uns["iroot"] = int(adata.obs_names.get_loc(root))
        sc.tl.diffmap(adata)
        sc.tl.dpt(adata)
        adata.obs[key_added] = adata.obs["dpt_pseudotime"]
    record(adata, "trajectory", {"groupby": groupby, "root": root}, backend="scanpy")
    sync_obs(data, mod)
    return data


def velocity(
    data,
    *,
    mod="gex",
    mode="stochastic",
    preprocess=True,
    preprocessing_kwargs=None,
    moments_kwargs=None,
    dynamics_kwargs=None,
    velocity_kwargs=None,
    graph_kwargs=None,
):
    """Run scVelo on a copy while preserving the input assays.

    Requires spliced and unspliced layers. Returns the working AnnData, including
    normalized splicing layers and any feature filtering performed by scVelo.
    """
    scv = dependency("scvelo", "trajectory")
    adata = modality(data, mod)
    if mode not in {"deterministic", "stochastic", "dynamical"}:
        raise ValueError("Unsupported RNA velocity mode")
    for layer in ("spliced", "unspliced"):
        counts(adata, layer)
    working = adata.copy()
    if preprocess:
        scv.pp.filter_and_normalize(working, **(preprocessing_kwargs or {}))
    scv.pp.moments(working, **(moments_kwargs or {}))
    if mode == "dynamical":
        scv.tl.recover_dynamics(working, **(dynamics_kwargs or {}))
    scv.tl.velocity(working, mode=mode, **(velocity_kwargs or {}))
    scv.tl.velocity_graph(working, **(graph_kwargs or {}))
    record(working, "velocity", {"mode": mode, "preprocess": preprocess}, backend="scvelo")
    return working


def palantir(
    data,
    *,
    root,
    mod="gex",
    use_rep="X_pca",
    diffusion_kwargs=None,
    multiscale_kwargs=None,
    **kwargs,
):
    """Infer Palantir pseudotime, entropy and branch probabilities from a named root cell."""
    module = dependency("palantir", "trajectory")
    adata = modality(data, mod)
    if root not in adata.obs_names:
        raise ValueError("root must name an observed cell")
    module.utils.run_diffusion_maps(adata, pca_key=use_rep, **(diffusion_kwargs or {}))
    module.utils.determine_multiscale_space(adata, **(multiscale_kwargs or {}))
    result = module.core.run_palantir(adata, root, **kwargs)
    record(adata, "palantir", {"root": root, "use_rep": use_rep}, backend="palantir")
    sync_obs(data, mod)
    return result
