"""Descriptive diagnostics for previously computed embeddings, labels and trajectories."""

import itertools

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import make_smoothing_spline

from .._core import _labels, modality
from ._summaries import feature_values, names


def dynamic_features(
    data,
    features,
    *,
    pseudotime="dpt_pseudotime",
    branch=None,
    bins=30,
    min_cells=5,
    smoothing=0.001,
    layer=None,
    mod="gex",
):
    """Fit descriptive, count-weighted smoothing splines to binned feature means.

    Time bins are shared across branches. Unsupported bins remain missing. Fits use
    normalized time, never extrapolate and require five consecutive supported bins.
    The amplitude is the fitted range within a branch, not a significance test.
    """
    adata = modality(data, mod)
    features = names(features)
    t = adata.obs[pseudotime].to_numpy(dtype=float)
    if not np.isfinite(t).all() or np.ptp(t) == 0:
        raise ValueError("Use nonconstant finite pseudotime on the selected cells")
    if (
        not isinstance(bins, int)
        or bins < 5
        or not isinstance(min_cells, int)
        or min_cells < 1
        or smoothing < 0
        or not np.isfinite(smoothing)
    ):
        raise ValueError("Expected bins >= 5, min_cells >= 1 and nonnegative smoothing")
    groups = _labels(adata, branch) if branch else np.repeat("All", len(t))
    edges = np.linspace(t.min(), t.max(), bins + 1)
    centers = (edges[1:] + edges[:-1]) / 2
    codes = np.searchsorted(edges[1:-1], t, side="right")
    x = (centers - t.min()) / np.ptp(t)
    rows = []
    for feature in features:
        v = feature_values(adata, feature, layer)
        for g in pd.unique(groups):
            mask = (groups == g) & np.isfinite(v)
            count = np.bincount(codes[mask], minlength=bins)
            total = np.bincount(codes[mask], weights=v[mask], minlength=bins)
            mean = np.divide(total, count, out=np.full(bins, np.nan), where=count >= min_cells)
            fit = np.full(bins, np.nan)
            indices = np.flatnonzero(count >= min_cells)
            for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
                if len(run) >= 5:
                    weights = count[run] / count[run].mean()
                    fit[run] = make_smoothing_spline(x[run], mean[run], w=weights, lam=smoothing)(
                        x[run]
                    )
            finite = np.isfinite(fit)
            rows.append(
                pd.DataFrame(
                    {
                        "feature": feature,
                        "branch": g,
                        "pseudotime": centers,
                        "n_cells": count,
                        "mean": mean,
                        "fitted": fit,
                        "amplitude": np.ptp(fit[finite]) if finite.any() else np.nan,
                        "peak": centers[np.nanargmax(fit)] if finite.any() else np.nan,
                    }
                )
            )
    table = pd.concat(rows, ignore_index=True)
    table.attrs.update(
        pseudotime=pseudotime, branch=branch, layer=layer, min_cells=min_cells, smoothing=smoothing
    )
    return table


def integration_metrics(
    data,
    *,
    batch_key,
    label_key,
    representations=(),
    graphs=(),
    n_neighbors=15,
    condition_key=None,
    mod="gex",
):
    """Compare local mixing and label preservation on existing spaces or weighted graphs.

    Mixing is the fraction of edge mass crossing batches, not corrected for imbalance.
    Return per-label means so rare populations can be reviewed separately.
    """
    from sklearn.neighbors import kneighbors_graph

    adata = modality(data, mod)
    batches = _labels(adata, batch_key)
    labels = _labels(adata, label_key)
    confounded = False
    if condition_key is not None:
        import warnings

        condition = _labels(adata, condition_key)
        design = pd.crosstab(batches, condition)
        confounded = len(design.columns) > 1 and (design.gt(0).sum(1) == 1).all()
        if confounded:
            warnings.warn(
                "Condition is confounded with batch. Mixing cannot distinguish them.",
                UserWarning,
                stacklevel=2,
            )
    reps = [representations] if isinstance(representations, str) else list(representations)
    graphs = [graphs] if isinstance(graphs, str) else list(graphs)
    keys = names(reps + graphs)
    rows = []
    for key in keys:
        if key in reps:
            graph = kneighbors_graph(adata.obsm[key], n_neighbors, include_self=False)
        else:
            graph = sparse.csr_matrix(adata.obsp[key], copy=True, dtype=float)
        if not np.isfinite(graph.data).all() or np.any(graph.data < 0):
            raise ValueError("Graph weights must be nonnegative and finite")
        graph.setdiag(0)
        graph.eliminate_zeros()
        edges = graph.tocoo()
        i, j = edges.row, edges.col
        total = np.bincount(i, weights=edges.data, minlength=len(labels))

        frame = pd.DataFrame(
            {
                "label": labels,
                "cross_batch": _fraction(edges, total, batches[i] != batches[j]),
                "same_label": _fraction(edges, total, labels[i] == labels[j]),
            }
        )
        out = frame.groupby("label").agg(
            n_cells=("label", "size"),
            covered=("cross_batch", "count"),
            cross_batch=("cross_batch", "mean"),
            same_label=("same_label", "mean"),
        )
        out["n_batches"] = pd.Series(batches).groupby(labels).nunique()
        if condition_key is not None:
            out["confounded"] = bool(confounded)
        rows.append(out.reset_index().assign(representation=key))
    return pd.concat(rows, ignore_index=True)


def cluster_transitions(data, keys, *, mod="gex"):
    """Count shared cells between adjacent clusterings. Links do not imply lineage."""
    adata = modality(data, mod)
    keys = names(keys)
    if len(keys) < 2:
        raise ValueError("Supply at least two cluster columns")
    tables = []
    for a, b in itertools.pairwise(keys):
        table = pd.DataFrame({"source": _labels(adata, a), "target": _labels(adata, b)})
        pairs = table.value_counts(sort=False).rename("n_cells").reset_index()
        pairs["source_fraction"] = pairs.n_cells / pairs.groupby("source").n_cells.transform("sum")
        pairs["target_fraction"] = pairs.n_cells / pairs.groupby("target").n_cells.transform("sum")
        tables.append(pairs.assign(left=a, right=b))
    return pd.concat(tables, ignore_index=True)


def _fraction(edges, total, match):
    numerator = np.bincount(edges.row, weights=edges.data * match, minlength=len(total))
    return np.divide(numerator, total, out=np.full(len(total), np.nan), where=total > 0)
