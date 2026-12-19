"""Single-panel cell annotations, expression and sample-level intervals."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np
import pandas as pd

from .._core import modality
from ..tl._detection import _gene_counts, _group_keys
from ..tl._detection import gene_detection as _summarize
from ._output import finish_plot

_COLORS = (
    "#9F4E3A",
    "#D39359",
    "#197B7B",
    "#6C8753",
    "#795F96",
    "#AE6996",
    "#466FA5",
    "#AF8C33",
    "#586675",
)
_INK = "#253749"
_MUTED = "#536575"


def _colors(adata, groupby, palette):
    from matplotlib import colormaps

    series = adata.obs[groupby]
    if isinstance(series.dtype, pd.CategoricalDtype):
        levels = series.cat.categories
        if palette is None:
            palette = adata.uns.get(f"{groupby}_colors")
    else:
        levels = pd.unique(series)
    if isinstance(palette, Mapping):
        return {key: palette[key] for key in pd.unique(series)}
    if palette is None:
        palette = _COLORS if len(levels) <= len(_COLORS) else "tab20"
    if isinstance(palette, str):
        palette = colormaps[palette](np.linspace(0, 1, len(levels)))
    if len(palette) < len(levels):
        raise ValueError("Provide one color per cell type")
    return dict(zip(levels, palette))


def _coordinates(adata, basis, groupby, sample_col, max_cells, random_state):
    keys = _group_keys(adata, groupby, sample_col)
    key = basis if basis in adata.obsm else f"X_{basis}"
    xy = np.asarray(adata.obsm[key])
    if xy.ndim != 2 or xy.shape[1] < 2 or not len(xy) or not np.isfinite(xy[:, :2]).all():
        raise ValueError(f"{key} needs two finite coordinates per cell")
    rng = np.random.default_rng(random_state)
    idx = np.arange(adata.n_obs)
    if max_cells is not None:
        if isinstance(max_cells, bool) or not isinstance(max_cells, Integral) or max_cells < 1:
            raise ValueError("max_cells must be a positive integer or None")
        groups = adata.obs.groupby(keys, observed=True, sort=False).indices
        idx = np.concatenate(
            [
                rng.choice(i, max_cells, replace=False) if len(i) > max_cells else i
                for i in groups.values()
            ]
        )
    rng.shuffle(idx)
    return xy[idx, :2], idx


def _axes(ax, figsize, title):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.set_title(title, fontsize=13, weight="bold", color=_INK, pad=12)
    return ax


def _map_axes(ax, figsize, title, xy):
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(figsize=figsize)
        ax.figure.subplots_adjust(left=0.04, right=0.96, bottom=0.19, top=0.91)
    ax = _axes(ax, figsize, title)
    ax.set_axis_off()
    ax.set_aspect("equal", adjustable="box")
    ax.update_datalim(xy)
    ax.autoscale_view()
    ax.margins(0.04)
    return ax


def celltype_embedding(
    data,
    *,
    groupby="cell_type",
    sample_col="sample_id",
    basis="umap",
    max_cells=50,
    random_state=0,
    palette=None,
    size=5,
    alpha=0.7,
    legend_cols=3,
    title="Cell types",
    figsize=(5, 5),
    ax=None,
    mod="gex",
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Color existing coordinates by cell type. Cap cells per sample and type.

    Set sample_col=None for sampling by type alone or max_cells=None for all cells.
    """
    from matplotlib.lines import Line2D

    adata = modality(data, mod)
    xy, idx = _coordinates(adata, basis, groupby, sample_col, max_cells, random_state)
    colors = _colors(adata, groupby, palette)
    labels = adata.obs[groupby].to_numpy()[idx]
    ax = _map_axes(ax, figsize, title, xy)
    ax.scatter(
        *xy.T, c=[colors[k] for k in labels], s=size, alpha=alpha, linewidths=0, rasterized=True
    )
    used = set(labels)
    handles = [
        Line2D([], [], marker="o", color=color, linestyle="", markersize=6, label=str(k))
        for k, color in colors.items()
        if k in used
    ]
    ax.legend(
        handles=handles,
        ncol=legend_cols,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        frameon=False,
        fontsize=9,
        handlelength=0.8,
        columnspacing=1.2,
        labelcolor=_INK,
    )
    return finish_plot(ax, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def gene_embedding(
    data,
    gene,
    *,
    groupby="cell_type",
    sample_col="sample_id",
    basis="umap",
    layer="counts",
    max_cells=50,
    random_state=0,
    vmax=None,
    cmap=None,
    size=5,
    alpha=0.8,
    title=None,
    figsize=(5, 5),
    ax=None,
    mod="gex",
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Show log1p(counts per 10,000) on the same stratified sample as celltype_embedding.

    Zero counts are grey. The default upper color limit is the 99th percentile
    of positive expression across all cells. Raw integer counts are required.
    """
    from matplotlib.colors import LinearSegmentedColormap

    adata = modality(data, mod)
    xy, idx = _coordinates(adata, basis, groupby, sample_col, max_cells, random_state)
    values, totals = _gene_counts(adata, gene, layer)
    expr = np.log1p(np.divide(1e4 * values, totals, out=np.zeros_like(values), where=totals > 0))
    if vmax is None:
        vmax = np.quantile(expr[expr > 0], 0.99) if np.any(expr > 0) else 1
    if not np.isfinite(vmax) or vmax <= 0:
        raise ValueError("vmax must be positive and finite")
    if cmap is None:
        cmap = LinearSegmentedColormap.from_list("rna", ["#ECA276", "#AD4934", "#621C2A"])
    ax = _map_axes(ax, figsize, gene if title is None else title, xy)
    positive = expr[idx] > 0
    ax.scatter(*xy[~positive].T, c="#CCD5DC", s=size, alpha=0.55, linewidths=0, rasterized=True)
    if positive.any():
        loc = np.flatnonzero(positive)
        loc = loc[np.argsort(expr[idx[loc]])]
        points = ax.scatter(
            *xy[loc].T,
            c=expr[idx[loc]],
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            s=size,
            alpha=alpha,
            linewidths=0,
            rasterized=True,
        )
        bar = ax.figure.colorbar(
            points, cax=ax.inset_axes([0.16, -0.105, 0.68, 0.03]), orientation="horizontal"
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=8, colors=_MUTED)
        cap = "≥" if expr[idx].max() > vmax else ""
        bar.set_ticks([0, vmax], labels=["0", f"{cap}{vmax:.3g}"])
        bar.ax.set_title(f"{gene}   log1p(CP10K)", fontsize=9, color=_INK, pad=5)
        bar.set_label("Gray cells: undetected", size=9, color=_MUTED)
    else:
        ax.text(
            0.5,
            0,
            f"{gene} undetected in displayed cells",
            ha="center",
            transform=ax.transAxes,
            fontsize=9,
            color=_MUTED,
        )
    return finish_plot(ax, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def _intervals(
    data,
    gene,
    metric,
    groupby,
    sample_col,
    layer,
    min_cells,
    order,
    palette,
    title,
    figsize,
    ax,
    mod,
):
    from matplotlib.ticker import MaxNLocator

    adata = modality(data, mod)
    frame = _summarize(
        adata, gene, groupby=groupby, sample_col=sample_col, layer=layer, min_cells=min_cells
    )
    if frame.cpm.isna().any():
        raise ValueError(
            "Zero total counts in a retained sample and cell type. Filter empty cells first."
        )
    grouped = frame.groupby("cell_type", observed=True, sort=False)
    stats = grouped[metric].quantile([0.25, 0.5, 0.75]).unstack()
    stats.columns = ["q1", "median", "q3"]
    stats["n_samples"] = grouped.size()
    if order is None:
        order = grouped.detection_pct.median().sort_values(ascending=False, kind="stable").index
    if len(order) != len(stats) or set(order) != set(stats.index):
        raise ValueError("order must list each eligible cell type once, from top to bottom")
    stats = stats.loc[list(order)]
    colors = _colors(adata, groupby, palette)
    c = [colors[k] for k in stats.index]
    ax = _axes(ax, figsize or (6, max(3, 1.5 + 0.4 * len(stats))), title)
    y = np.arange(len(stats))
    ax.hlines(y, stats.q1, stats.q3, colors=c, linewidth=1.7)
    ax.scatter(stats["median"], y, c=c, s=36, edgecolors="white", linewidths=0.65, zorder=3)
    ax.set_yticks(y, [f"{k}  ({n})" for k, n in stats.n_samples.items()])
    ax.set_ylim(len(stats) - 0.45, -0.55)
    end = stats.q3.max() or 1
    ax.set_xlim(-0.02 * end, 1.06 * end)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel(
        "Positive cells (%)" if metric == "detection_pct" else "Pseudobulk CPM",
        fontsize=10,
        color=_INK,
        labelpad=7,
    )
    ax.tick_params(axis="both", length=0, labelsize=10, colors=_MUTED, pad=6)
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.grid(axis="x", color="#E1E7EA", linewidth=0.7)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#B5C1CA")
    ax.cellscope_table = stats
    ax.cellscope_samples = frame
    return ax


def gene_detection(
    data,
    gene,
    *,
    groupby="cell_type",
    sample_col="sample_id",
    layer="counts",
    min_cells=20,
    order=None,
    palette=None,
    title=None,
    figsize=None,
    ax=None,
    mod="gex",
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Plot median and IQR of positive cell percentages across eligible samples."""
    ax = _intervals(
        data,
        gene,
        "detection_pct",
        groupby,
        sample_col,
        layer,
        min_cells,
        order,
        palette,
        f"{gene} detection" if title is None else title,
        figsize,
        ax,
        mod,
    )
    return finish_plot(ax, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def gene_abundance(
    data,
    gene,
    *,
    groupby="cell_type",
    sample_col="sample_id",
    layer="counts",
    min_cells=20,
    order=None,
    palette=None,
    title=None,
    figsize=None,
    ax=None,
    mod="gex",
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Plot median and IQR of sample-level pseudobulk CPM in detection order."""
    ax = _intervals(
        data,
        gene,
        "cpm",
        groupby,
        sample_col,
        layer,
        min_cells,
        order,
        palette,
        f"{gene} abundance" if title is None else title,
        figsize,
        ax,
        mod,
    )
    return finish_plot(ax, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)
