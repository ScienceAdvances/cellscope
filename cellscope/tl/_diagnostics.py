"""Single-cell diagnostics on named cells, with no implicit model fitting."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order
from scipy.special import xlogy

from .._core import dependency, modality, record
from ._summaries import annotation_confidence, names


def annotation_review(
    data,
    *,
    markers,
    groupby,
    key="celltypist_probabilities",
    labels=None,
    layer=None,
    min_score=0.5,
    min_margin=0.1,
    min_support=0.0,
    mod="gex",
):
    """Compare predictions with mean standardized marker expression per cell.

    Pass a mapping of every model class to a positive marker panel. Markers are
    standardized across cells. Unresolved predictions remain in the output.
    """
    a = modality(data, mod)
    review = annotation_confidence(
        data,
        key=key,
        labels=labels,
        groupby=groupby,
        min_score=min_score,
        min_margin=min_margin,
        mod=mod,
    )
    classes = pd.Index(labels if labels is not None else a.obsm[key].columns)
    if set(markers) != set(classes) or not np.isfinite(min_support):
        raise ValueError("Supply one marker panel per class and a finite support threshold")
    x = a.X if layer is None else a.layers[layer]
    scores = []
    for label in classes:
        genes = names(markers[label])
        ids = a.var_names.get_indexer(genes)
        if min(ids) < 0:
            raise KeyError(f"Missing markers for {label}: {np.asarray(genes)[ids < 0].tolist()}")
        block = x[:, ids]
        block = np.asarray(block.toarray() if sparse.issparse(block) else block, dtype=float)
        if not np.isfinite(block).all():
            raise ValueError("Marker expression must be finite")
        sd = block.std(0)
        if not (sd > 0).any():
            raise ValueError(f"No variable markers for {label}")
        scores.append(((block[:, sd > 0] - block.mean(0)[sd > 0]) / sd[sd > 0]).mean(1))
    values = np.column_stack(scores)
    best = values.max(1)
    clear = ((values == best[:, None]).sum(1) == 1) & (best > min_support)
    review["marker_label"] = pd.Series(classes.take(values.argmax(1)), index=a.obs_names).where(
        clear
    )
    review["marker_score"] = values[np.arange(len(a)), classes.get_indexer(review.prediction)]
    review["conflict"] = clear & review.marker_label.ne(review.prediction)
    review["review_label"] = review.prediction.mask(review.uncertain | review.conflict, "Unknown")
    review.attrs.update(
        key=key, layer=layer, min_support=min_support, min_score=min_score, min_margin=min_margin
    )
    return review


def resolution_stability(
    data,
    *,
    resolutions=(0.25, 0.5, 1.0, 1.5),
    graph="connectivities",
    repeats=5,
    fraction=0.8,
    random_state=0,
    mod="gex",
):
    """Run Leiden on induced subsamples of one fixed graph and compare shared cells.

    Returns a summary and full-graph labels by resolution. No resolution is
    automatically chosen. Single-cluster solutions can be perfectly stable.
    """
    from sklearn.metrics import adjusted_rand_score

    ig = dependency("igraph", "clustering")
    la = dependency("leidenalg", "clustering")
    a = modality(data, mod)
    w = sparse.csr_matrix(a.obsp[graph], dtype=float, copy=True)
    if not np.isfinite(w.data).all() or (w.data < 0).any():
        raise ValueError("Graph weights must be finite and nonnegative")
    res = np.asarray(names(resolutions), float)
    if (
        not np.isfinite(res).all()
        or len(np.unique(res)) != len(res)
        or min(res) <= 0
        or not isinstance(repeats, int)
        or repeats < 2
        or not 0.5 < fraction <= 1
        or len(a) < 4
    ):
        raise ValueError(
            "Use positive resolutions, repeats >= 2, fraction in (0.5, 1] and at least four cells"
        )
    w = w.maximum(w.T)
    w.eliminate_zeros()
    rng = np.random.default_rng(random_state)
    n = len(a)
    ids = [np.arange(n)] + [
        np.sort(rng.choice(n, int(np.ceil(fraction * n)), replace=False)) for _ in range(repeats)
    ]
    groups = pd.DataFrame(index=a.obs_names)
    rows = []
    for r in res:
        runs = []
        for j, idx in enumerate(ids):
            edges = sparse.triu(w[idx][:, idx], k=1).tocoo()
            if not edges.nnz:
                raise ValueError("A sample has no edges. Increase fraction or inspect the graph")
            sub = ig.Graph(
                n=len(idx), edges=list(zip(edges.row.tolist(), edges.col.tolist())), directed=False
            )
            fit = la.find_partition(
                sub,
                la.RBConfigurationVertexPartition,
                weights=edges.data.tolist(),
                resolution_parameter=float(r),
                seed=random_state + j,
            )
            runs.append(pd.Series(fit.membership, index=idx))
        sizes = runs[0].value_counts()
        groups["leiden_" + np.format_float_positional(r, trim="-")] = pd.Categorical(
            runs[0].to_numpy().astype(str)
        )
        ari = []
        for x, y in combinations(runs[1:], 2):
            overlap = x.index.intersection(y.index)
            if len(overlap) < 2:
                raise ValueError("Insufficient common cells. Increase fraction")
            ari.append(adjusted_rand_score(x.loc[overlap], y.loc[overlap]))
        rows.append((r, len(sizes), sizes.min(), np.mean(ari), np.min(ari), len(ari)))
    stats = pd.DataFrame(
        rows, columns=["resolution", "n_clusters", "smallest", "mean_ari", "min_ari", "n_pairs"]
    )
    stats.attrs.update(graph=graph, fraction=fraction, repeats=repeats, random_state=random_state)
    return stats, groups


def fate_probabilities(
    data,
    *,
    terminal_key,
    terminal_states,
    transition_key="connectivities",
    pseudotime=None,
    key_added="fate",
    mod="gex",
):
    """Compute absorbing random-walk hitting probabilities for specified terminal labels.

    The transition matrix must have sources in rows. Optionally keep only
    nondecreasing pseudotime edges. Probability entering a closed nonterminal
    component remains unresolved and is never redistributed over known fates.
    """
    from scipy.sparse.linalg import splu

    a = modality(data, mod)
    states = names(terminal_states)
    labels = a.obs[terminal_key]
    if not set(states).issubset(labels.dropna()) or len(set(map(str, states))) != len(states):
        raise ValueError("Supply distinct observed terminal states")
    w = sparse.csr_matrix(a.obsp[transition_key], dtype=float, copy=True)
    if not np.isfinite(w.data).all() or (w.data < 0).any():
        raise ValueError("Use finite nonnegative transition weights")
    w.setdiag(0)
    if pseudotime is not None:
        time = a.obs[pseudotime].to_numpy(float)
        if not np.isfinite(time).all():
            raise ValueError("Pseudotime must be finite")
        w.data[time[w.indices] < np.repeat(time, np.diff(w.indptr))] = 0
    w.eliminate_zeros()
    mass = np.asarray(w.sum(1)).ravel()
    w = (sparse.diags(np.divide(1, mass, out=np.zeros_like(mass), where=mass > 0)) @ w).tocsr()
    result = np.column_stack([labels.eq(s).fillna(False).to_numpy(dtype=float) for s in states])
    terminal = result.sum(1) > 0
    # A temporary source connects all terminal cells for one reverse traversal.
    reverse = sparse.bmat(
        [[w.T, None], [sparse.csr_matrix(terminal[None, :]), sparse.csr_matrix((1, 1))]],
        format="csr",
    )
    reachable = breadth_first_order(reverse, len(a), directed=True, return_predecessors=False)[1:]
    transient = reachable[~terminal[reachable]]
    if len(transient):
        block = w[transient]
        solver = splu((sparse.eye(len(transient)) - block[:, transient]).tocsc())
        result[transient] = solver.solve(block @ result)
    if not np.isfinite(result).all() or np.any(result < -1e-7) or np.any(result.sum(1) > 1 + 1e-7):
        raise ValueError("Unstable transition solve. Check graph weights")
    result = np.clip(result, 0, 1)
    result /= np.maximum(1, result.sum(1, keepdims=True))
    remaining = np.clip(1 - result.sum(1), 0, 1)
    out = pd.DataFrame(result, index=a.obs_names, columns=list(map(str, states)))
    a.obsm[key_added] = out
    a.obs[key_added + "_unresolved"] = remaining
    probs = np.column_stack([result, remaining])
    a.obs[key_added + "_entropy"] = -xlogy(probs, probs).sum(1)
    record(
        a,
        key_added,
        {
            "terminal_key": terminal_key,
            "terminal_states": list(out.columns),
            "transition_key": transition_key,
            "pseudotime": pseudotime,
        },
    )
    return out


def trajectory_modules(trends, *, branch, n_modules=3):
    """Cluster complete, nonconstant fitted trends by shape within one branch."""
    from scipy.cluster.hierarchy import cut_tree, linkage

    sub = trends.loc[trends.branch == branch]
    fit = sub.pivot(index="feature", columns="pseudotime", values="fitted").sort_index(axis=1)
    keep = np.isfinite(fit).all(axis=1) & (fit.std(axis=1) > 0)
    x = fit[keep]
    if not isinstance(n_modules, int) or not 2 <= n_modules <= len(x):
        raise ValueError("Need at least n_modules >= 2 complete, variable trajectories")
    z = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0)
    ids = cut_tree(linkage(z.to_numpy(), method="ward"), n_clusters=n_modules).ravel()
    order = (
        pd.Series(ids, index=x.index)
        .groupby(ids)
        .apply(lambda g: z.loc[g.index].mean().idxmax())
        .sort_values()
    )
    res = pd.DataFrame(index=fit.index)
    res["module"] = "Unassigned"
    res.loc[x.index, "module"] = [f"M{order.index.get_loc(i) + 1}" for i in ids]
    res["peak"] = x.idxmax(axis=1)
    res["amplitude"] = x.max(axis=1) - x.min(axis=1)
    return res.assign(branch=branch).reset_index()
