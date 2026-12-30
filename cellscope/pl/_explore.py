"""Visual diagnostics for existing models and exploratory summaries."""

import numpy as np
import pandas as pd

from .._core import modality
from ..tl._explore import cluster_transitions
from ..tl._summaries import names
from ._comparisons import matrix_plot
from ._output import finish_plot
from ._style import DIVERGING, clean, label_points, obs_colors, palette, panels


def dynamic_plot(
    table,
    *,
    features=None,
    ncols=3,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Plot bin means and smoothing splines from tl.dynamic_features; breaks show gaps."""
    features = list(table.feature.unique()) if features is None else names(features)
    colors = palette(table.branch.unique())
    axes = panels(len(features), ncols, ax=ax)
    for axis, feature in zip(axes, features):
        part = table.loc[table.feature.eq(feature)]
        if part.empty:
            raise ValueError(f"No trend for {feature}")
        for k, block in part.groupby("branch", observed=True):
            block = block.sort_values("pseudotime")
            axis.scatter(block.pseudotime, block["mean"], s=16, color=colors[k], alpha=0.6)
            axis.plot(block.pseudotime, block.fitted, lw=2, color=colors[k], label=k)
        axis.set(xlabel="Pseudotime", ylabel="Expression")
        clean(axis, feature)
        if axis == axes[0]:
            axis.legend(frameon=False, fontsize=8)
        axis.cellscope_table = part.copy()
    return finish_plot(
        axes[0] if len(axes) == 1 else axes,
        filename=filename,
        outdir=outdir,
        formats=formats,
        dpi=dpi,
        show=show,
    )


def dynamic_heatmap(
    table,
    *,
    branch=None,
    top_n=40,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Show the largest fitted amplitudes, ordered by peak time within one branch."""
    part = table if branch is None else table.loc[table.branch.eq(branch)]
    if part.branch.nunique() != 1:
        raise ValueError("Select a single branch")
    ranked = (
        part.dropna(subset=["amplitude"]).drop_duplicates("feature").nlargest(top_n, "amplitude")
    )
    if ranked.empty:
        raise ValueError("No supported trends; check coverage and min_cells")
    order = ranked.sort_values("peak").feature
    wide = part.pivot(index="feature", columns="pseudotime", values="fitted").loc[order]
    z = wide.sub(wide.mean(axis=1), axis=0).div(wide.std(axis=1, ddof=0).replace(0, 1), axis=0)
    axis = matrix_plot(z, ax, DIVERGING, "Row z-score", center=True)
    ticks = np.unique(np.linspace(0, len(wide.columns) - 1, 5).astype(int))
    axis.set_xticks(ticks, [f"{v:.2g}" for v in wide.columns[ticks]], rotation=0, ha="center")
    axis.set(xlabel="Pseudotime", title=str(part.branch.iloc[0]))
    axis.cellscope_fitted = wide
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def cluster_tree(
    data,
    keys,
    *,
    min_fraction=0,
    mod="gex",
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Draw cluster overlaps. Edges scale with source fraction, nodes with population."""
    keys = names(keys)
    table = cluster_transitions(data, keys, mod=mod)
    if not 0 <= min_fraction <= 1:
        raise ValueError("min_fraction must be between zero and one")
    obs = modality(data, mod).obs
    counts = [obs[k].astype(str).value_counts().sort_index() for k in keys]
    axis = panels(1, ax=ax, size=(max(5, 1.6 * len(keys)), max(4, 0.55 * max(map(len, counts)))))[0]
    colors = palette(keys)
    positions = {}
    for i, (key, sizes) in enumerate(zip(keys, counts)):
        for j, (label, count) in enumerate(sizes.items()):
            y = 1 - (j + 0.5) / len(sizes)
            positions[key, label] = (i, y)
            axis.scatter(i, y, s=40 + 600 * count / len(obs), color=colors[key], zorder=2)
            axis.annotate(label, (i, y), xytext=(9, 6), textcoords="offset points", fontsize=8)
    for edge in table.itertuples():
        if edge.source_fraction >= min_fraction:
            a, b = positions[edge.left, edge.source], positions[edge.right, edge.target]
            axis.plot(
                *zip(a, b),
                color=colors[edge.left],
                alpha=0.5,
                lw=3 * edge.source_fraction,
                zorder=1,
            )
    axis.set_xticks(range(len(keys)), keys)
    axis.set(yticks=[], ylim=(0, 1), xlim=(-0.3, len(keys) - 0.6))
    axis.spines[:].set_visible(False)
    axis.cellscope_table = table
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def paga(
    data,
    *,
    basis="umap",
    threshold=0.1,
    mod="gex",
    palette=None,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Overlay saved PAGA connectivity on median group coordinates without recomputation."""
    from scipy import sparse

    adata = modality(data, mod)
    graph = adata.uns["paga"]
    key = graph["groups"]
    groups = adata.obs[key]
    if not isinstance(groups.dtype, pd.CategoricalDtype) or groups.isna().any():
        raise ValueError("PAGA requires its original, complete categorical groups")
    levels = groups.cat.categories
    edges = sparse.triu(graph["connectivities"], k=1).tocoo()
    if edges.shape != (len(levels), len(levels)) or (groups.value_counts() == 0).any():
        raise ValueError("PAGA group labels do not match the stored graph")
    xy = np.asarray(adata.obsm[basis if basis in adata.obsm else f"X_{basis}"])[:, :2]
    colors = obs_colors(adata, key, palette)
    centers = np.array([np.median(xy[groups == k], axis=0) for k in levels])
    axis = panels(1, ax=ax, size=(5, 4.5))[0]
    axis.scatter(
        *xy.T, c=[colors[k] for k in groups], s=4, alpha=0.24, linewidths=0, rasterized=True
    )
    for i, j, w in zip(edges.row, edges.col, edges.data):
        if w >= threshold:
            axis.plot(*centers[[i, j]].T, color="#526678", lw=4 * w, alpha=0.8)
    axis.scatter(*centers.T, c=[colors[k] for k in levels], s=95, edgecolors="white", zorder=3)
    axis.set_aspect("equal")
    axis.set_axis_off()
    label_points(axis, zip(*centers.T, levels))
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def communication(
    table,
    *,
    kind="dot",
    score="magnitude_rank",
    lower_better=True,
    source="source",
    target="target",
    ligand="ligand_complex",
    receptor="receptor_complex",
    top_n=15,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Plot a single LIANA result. Heatmap cells count supplied distinct pairs, not strength."""
    if kind not in {"dot", "count"} or top_n < 1:
        raise ValueError("Use dot or count and a positive top_n")
    ids = [source, target, ligand, receptor]
    if table.empty or table[ids].isna().any().any() or table.duplicated(ids).any():
        raise ValueError("Expected one result per sender, receiver, ligand and receptor")
    if kind == "count":
        values = table.groupby([source, target], observed=True).size().unstack(fill_value=0)
        axis = matrix_plot(values, ax, "YlOrRd", "Pairs in table")
        axis.set(xlabel="Receiver", ylabel="Sender")
    else:
        data = (
            table.loc[np.isfinite(table[score])].sort_values(score, ascending=lower_better).copy()
        )
        if data.empty:
            raise ValueError("No finite scores")
        pairs = pd.MultiIndex.from_frame(data[[ligand, receptor]])
        interactions = pairs.unique()[:top_n]
        keep = pairs.isin(interactions)
        data = data.loc[keep]
        cells = pd.MultiIndex.from_frame(data[[source, target]])
        cols = cells.unique()
        axis = panels(
            1, size=(max(4, len(cols) * 0.65 + 2), max(3, len(interactions) * 0.32 + 1.5)), ax=ax
        )[0]
        obj = axis.scatter(
            cols.get_indexer(cells),
            interactions.get_indexer(pairs[keep]),
            c=data[score],
            cmap="viridis" if lower_better else "viridis_r",
            s=58,
        )
        axis.set_xticks(range(len(cols)), [f"{a} → {b}" for a, b in cols], rotation=50, ha="right")
        axis.set_yticks(range(len(interactions)), [f"{a} · {b}" for a, b in interactions])
        axis.set_ylim(len(interactions) - 0.5, -0.5)
        axis.set_xlim(-0.5, len(cols) - 0.5)
        clean(axis)
        axis.figure.colorbar(
            obj,
            ax=axis,
            shrink=0.65,
            label=f"{score} ({'lower' if lower_better else 'higher'} first)",
        )
        axis.cellscope_table = data
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)
