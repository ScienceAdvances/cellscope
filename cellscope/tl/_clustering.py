from __future__ import annotations

import numpy as np

from .. import _logging as feedback
from .. import _r as r
from .._core import counts, dependency, modality, record, sync_obs
from .._device import requested_device, run_scanpy, select_gpu


def pca(data, *, mod="gex", n_comps=50, device=None, **kwargs):
    adata = modality(data, mod)
    mask = kwargs.get("mask_var")
    if "mask_var" not in kwargs and not kwargs.get("obsm"):
        use_hvg = kwargs.get("use_highly_variable")
        if use_hvg or (use_hvg is None and "highly_variable" in adata.var):
            mask = "highly_variable"
    if isinstance(mask, str):
        mask = adata.var[mask].to_numpy()
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != (adata.n_vars,) or mask.dtype.kind != "b":
            raise ValueError("mask_var must be a boolean mask with one value per gene")
    n_vars = int(mask.sum()) if mask is not None else adata.n_vars
    if kwargs.get("obsm"):
        n_vars = adata.obsm[kwargs["obsm"]].shape[1]
    n_comps = min(n_comps, adata.n_obs - 1, n_vars - 1)
    if n_comps < 1:
        raise ValueError("PCA requires at least two cells and two selected genes")
    feedback.progress(f"PCA | {adata.n_obs:,} cells | {n_vars:,} selected features | {n_comps} components")
    run_scanpy(adata, "pp", "pca", device=device, n_comps=n_comps, **kwargs)
    return data


def umap(data, *, mod="gex", device=None, **kwargs):
    run_scanpy(modality(data, mod), "tl", "umap", device=device, **kwargs)
    return data


def leiden(data, *, mod="gex", resolution=1.0, key_added="leiden", device=None,
           flavor="auto", **kwargs):
    """Cluster with automatic dispatch, explicit cuGraph GPU, or native CPU flavors."""
    if flavor not in {"auto", "cugraph", "igraph", "leidenalg"}:
        raise ValueError("flavor must be auto/cugraph/igraph/leidenalg")
    if flavor == "cugraph":
        if device not in {None, "gpu", "auto"}:
            raise ValueError("flavor='cugraph' requires device='gpu' or 'auto'")
        device = "gpu"  # An explicit cuGraph request cannot silently use a CPU algorithm.
    elif flavor != "auto":
        if requested_device(device) == "gpu":
            raise RuntimeError(f"flavor={flavor!r} selects CPU; use flavor='auto' or 'cugraph' for GPU")
        kwargs["flavor"] = flavor
    run_scanpy(modality(data, mod), "tl", "leiden", device=device,
               resolution=resolution, key_added=key_added, **kwargs)
    adata = modality(data, mod)
    if key_added in adata.obs:
        feedback.info(f"Leiden | {adata.obs[key_added].nunique():,} clusters | saved obs['{key_added}']")
    sync_obs(data, mod)
    return data


def workflow(
    data,
    *,
    mod="gex",
    layer=None,
    n_top_genes=2000,
    n_pcs=30,
    n_neighbors=15,
    resolution=1.0,
    batch_key=None,
    random_state=0,
    device=None,
):
    """Run normalization, HVG, PCA, neighbors, UMAP, and Leiden on one modality."""
    from .. import pp

    pp.normalize(data, mod=mod, layer=layer, device=device)
    pp.highly_variable_genes(data, mod=mod, n_top_genes=n_top_genes, batch_key=batch_key, device=device)
    pca(data, mod=mod, n_comps=n_pcs, mask_var="highly_variable", random_state=random_state, device=device)
    adata = modality(data, mod)
    pp.neighbors(
        data,
        mod=mod,
        device=device,
        n_neighbors=min(n_neighbors, adata.n_obs - 1),
        n_pcs=adata.obsm["X_pca"].shape[1],
        random_state=random_state,
    )
    umap(data, mod=mod, random_state=random_state, device=device)
    gpu_clustering = select_gpu("workflow.Leiden", device=device)
    leiden(
        data,
        mod=mod,
        resolution=resolution,
        device="gpu" if gpu_clustering else "cpu",
        **({} if gpu_clustering else {"flavor": "igraph", "directed": False}),
        n_iterations=100 if gpu_clustering else 2,
        random_state=random_state,
    )
    record(
        adata,
        "workflow",
        {
            "random_state": random_state,
            "resolution": resolution,
            "n_pcs": n_pcs,
            "n_neighbors": n_neighbors,
        },
        backend="scanpy",
    )
    return data


def tsne(data, *, mod="gex", **kwargs):
    import scanpy as sc

    sc.tl.tsne(modality(data, mod), **kwargs)
    return data


def glmpca(
    data, *, mod="gex", layer="counts", n_comps=30, key_added="X_glmpca", backend="python", **kwargs
):
    """Fit GLM-PCA with the original author's Python port, or explicitly choose R.

    The Python backend requires a dense genes-by-cells count matrix.
    """
    adata = modality(data, mod)
    if not 0 < n_comps < min(adata.shape):
        raise ValueError("n_comps must be positive and smaller than both matrix dimensions")
    if backend == "python":
        gp = dependency("glmpca.glmpca", "glmpca")
        matrix = counts(adata, layer).T
        fit = gp.glmpca(
            matrix.toarray() if hasattr(matrix, "toarray") else matrix, n_comps, **kwargs
        )
    elif backend == "r":
        fit = r._call(
            """function(x, k, options) {
        fit <- do.call(glmpca::glmpca, c(list(Y=x, L=k), options))
        list(factors=fit$factors, loadings=fit$loadings)
        }""",
            packages=["glmpca"],
            x=counts(adata, layer).T,
            k=n_comps,
            options=kwargs,
        )
    else:
        raise ValueError("backend must be 'python' or 'r'")
    adata.obsm[key_added] = np.asarray(fit["factors"])
    adata.varm[f"{key_added}_loadings"] = np.asarray(fit["loadings"])
    params = {"layer": layer, "n_comps": n_comps}
    if backend == "r":
        r.record_r(adata, key_added, params, ["glmpca"])
    else:
        record(adata, key_added, params, backend="glmpca")
    return data
