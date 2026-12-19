from __future__ import annotations

import numpy as np

from .. import _r as r
from .._core import _labels, counts, dependency, modality, record, sync_obs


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


def slingshot(
    data,
    *,
    cluster_key,
    use_rep="X_pca",
    mod="gex",
    start_cluster=None,
    key_added="slingshot",
    backend="python",
    fit_kwargs=None,
    **kwargs,
):
    """Fit Slingshot with pyslingshot or R; store aligned lineage times and weights."""
    adata = modality(data, mod)
    labels = _labels(adata, cluster_key)
    if backend == "python":
        module = dependency("pyslingshot", "slingshot")
        levels = sorted(set(labels))
        if len(levels) < 2:
            raise ValueError("Slingshot needs at least two clusters")
        if start_cluster is None or str(start_cluster) not in levels:
            raise ValueError("Choose an observed start_cluster for Python Slingshot")
        codes = np.asarray([levels.index(label) for label in labels])
        onehot = np.eye(len(levels))[codes]
        fit = module.Slingshot(
            np.asarray(adata.obsm[use_rep]),
            cluster_labels_onehot=onehot,
            start_node=levels.index(str(start_cluster)),
            **kwargs,
        )
        fit.fit(**(fit_kwargs or {}))
        adata.obsm[f"{key_added}_pseudotime"] = np.column_stack(
            [curve.pseudotimes_interp for curve in fit.curves]
        )
        adata.obsm[f"{key_added}_weights"] = np.asarray(fit.cell_weights)
        adata.obs[f"{key_added}_pseudotime"] = fit.unified_pseudotime
        record(
            adata,
            key_added,
            {"cluster_key": cluster_key, "use_rep": use_rep, "start_cluster": start_cluster},
            backend="pyslingshot",
        )
        sync_obs(data, mod)
        return fit
    if backend != "r":
        raise ValueError("backend must be 'python' or 'r'")
    result = r._call(
        """function(x, clusters, start, options) {
        fit <- do.call(slingshot::slingshot,
            c(list(data=x, clusterLabels=clusters, start.clus=start), options))
        list(pseudotime=slingshot::slingPseudotime(fit),
             weights=slingshot::slingCurveWeights(fit), fit=fit)
    }""",
        packages=["slingshot"],
        x=np.asarray(adata.obsm[use_rep]),
        clusters=labels,
        start=start_cluster,
        options=kwargs,
    )
    for name in ("pseudotime", "weights"):
        adata.obsm[f"{key_added}_{name}"] = np.asarray(result[name])
    r.record_r(
        adata,
        key_added,
        {"cluster_key": cluster_key, "use_rep": use_rep, "start_cluster": start_cluster},
        ["slingshot"],
    )
    return result["fit"]


def tradeseq(
    data,
    *,
    mod="gex",
    layer="counts",
    trajectory_key="slingshot",
    n_knots=6,
    test="associationTest",
    random_state=0,
    **kwargs,
):
    """Fit R tradeSeq GAMs to Slingshot outputs; return a gene table and native fit."""
    if test not in {"associationTest", "startVsEndTest", "diffEndTest", "patternTest"}:
        raise ValueError("Unsupported tradeSeq test")
    adata = modality(data, mod)
    times = np.asarray(adata.obsm[f"{trajectory_key}_pseudotime"])
    weights = np.asarray(adata.obsm[f"{trajectory_key}_weights"])
    if times.shape != weights.shape or times.shape[0] != adata.n_obs:
        raise ValueError(
            "Pseudotime and lineage weights must be aligned cells-by-lineages matrices"
        )
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Lineage weights must be finite and nonnegative")
    if np.any(~np.isfinite(times) & (weights > 0)):
        raise ValueError("Positive lineage weights require finite pseudotimes")
    result = r._call(
        """function(x, genes, times, weights, knots, test, seed, options) {
        set.seed(seed); rownames(x) <- genes
        fit <- do.call(tradeSeq::fitGAM, c(list(counts=x, pseudotime=times,
                       cellWeights=weights, nknots=knots, verbose=FALSE), options))
        list(table=as.data.frame(getExportedValue("tradeSeq", test)(fit)), fit=fit)
    }""",
        packages=["tradeSeq"],
        x=counts(adata, layer).T,
        genes=adata.var_names,
        times=np.nan_to_num(times),
        weights=weights,
        knots=n_knots,
        test=test,
        seed=random_state,
        options=kwargs,
    )
    table = result["table"].rename_axis("gene").reset_index()
    r.record_r(
        adata,
        "tradeseq",
        {"layer": layer, "trajectory_key": trajectory_key, "test": test, "n_knots": n_knots},
        ["tradeSeq"],
    )
    adata.uns["cellscope"]["tradeseq"]["table"] = table
    return table, result["fit"]
