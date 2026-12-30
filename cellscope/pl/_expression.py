"""Faceted embeddings, feature distributions and annotated expression matrices."""

import numpy as np
import pandas as pd
from scipy import sparse

from .._core import modality
from ..tl._summaries import feature_values, names
from ._axes import embedding_axes, validate_axes
from ._comparisons import matrix_plot
from ._output import finish_plot
from ._style import DIVERGING, EXPRESSION, MUTED, clean, label_points, levels, obs_colors, panels


def _observed(series):
    if series.isna().any():
        raise ValueError(f"Missing values in {series.name}")
    observed = set(series)
    return [k for k in levels(series) if k in observed]


def split_embedding(
    data,
    *,
    groupby="cell_type",
    features=None,
    split_by=None,
    basis="umap",
    frameon=None,
    axis_length=0.12,
    axis_origin=(0.06, 0.06),
    dim1label=None,
    dim2label=None,
    layer=None,
    mod="gex",
    highlight=None,
    labels=False,
    palette=None,
    cmap=EXPRESSION,
    quantiles=(0, 0.99),
    max_cells=None,
    random_state=0,
    size=5,
    ncols=None,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Facet existing coordinates by condition. With features, share one scale per row.

    Omit frameon to keep bare panels. True shows full axes and False draws
    short arrows on each panel using the same fractions as dimplot.
    Numeric obs and expression columns are supported. Sampling is for display only.
    Color limits are estimated before sampling across all panels for each feature.
    """
    from matplotlib.lines import Line2D

    validate_axes(axis_origin, axis_length)
    prefix = basis.removeprefix("X_").upper()
    xlab = prefix + "1" if dim1label is None else dim1label
    ylab = prefix + "2" if dim2label is None else dim2label
    adata = modality(data, mod)
    key = basis if basis in adata.obsm else f"X_{basis}"
    xy = np.asarray(adata.obsm[key])[:, :2]
    if not len(xy) or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected two finite embedding coordinates")
    if not 0 <= quantiles[0] < quantiles[1] <= 1:
        raise ValueError("Expected ordered quantiles between zero and one")
    if max_cells is not None and (not isinstance(max_cells, int) or max_cells < 1):
        raise ValueError("max_cells must be a positive integer")
    groups = [None] if split_by is None else _observed(adata.obs[split_by])
    rows = [None] if features is None else names(features)
    if features is None:
        types = adata.obs[groupby]
        colors = obs_colors(adata, groupby, palette)
        active = _observed(types) if highlight is None else names(highlight)
        if set(active) - set(colors):
            raise ValueError("Unknown highlight category")
    elif highlight is not None or labels:
        raise ValueError("Labels and highlights apply to categorical panels only")
    rng = np.random.default_rng(random_state)
    samples = []
    for g in groups:
        idx = np.arange(len(xy)) if g is None else np.flatnonzero(adata.obs[split_by].eq(g))
        total = len(idx)
        if max_cells and total > max_cells:
            idx = rng.choice(idx, max_cells, replace=False)
        samples.append((g, idx, total))
    axes = panels(len(groups) * len(rows), ncols or len(groups), ax=ax, size=(3.7, 3.45))
    bounds = np.stack([xy.min(axis=0), xy.max(axis=0)])
    for i, feature in enumerate(rows):
        row = axes[i * len(groups) : (i + 1) * len(groups)]
        if feature is not None:
            values = feature_values(adata, feature, layer)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite feature values: {feature}")
            lo, hi = np.quantile(values, quantiles)
            if hi <= lo:
                lo, hi = values.min(), values.max()
                if hi <= lo:
                    hi = lo + 1
        for axis, (g, idx, total) in zip(row, samples):
            title = str(feature if feature is not None else groupby) if g is None else str(g)
            if g is not None and feature is not None:
                title = f"{feature} · {g}"
            count = f"{len(idx):,} / {total:,}" if len(idx) < total else f"{total:,}"
            axis.set_title(f"{title}   n={count}", fontsize=10, weight="bold")
            axis.cellscope_cells = adata.obs_names[idx]
            axis.update_datalim(bounds)
            axis.autoscale_view()
            axis.set_aspect("equal", adjustable="box")
            if frameon is None:
                axis.set_axis_off()
            else:
                embedding_axes(axis, frameon, axis_origin, axis_length, xlab, ylab)
            if feature is not None:
                idx = idx[np.argsort(values[idx], kind="stable")]
                points = axis.scatter(
                    *xy[idx].T,
                    c=values[idx],
                    s=size,
                    vmin=lo,
                    vmax=hi,
                    cmap=cmap,
                    linewidths=0,
                    rasterized=True,
                )
                axis.cellscope_limits = (lo, hi)
            else:
                shown = types.iloc[idx]
                foreground = shown.isin(active).to_numpy()
                if not foreground.all():
                    axis.scatter(
                        *xy[idx[~foreground]].T, s=size, c=MUTED, linewidths=0, rasterized=True
                    )
                axis.scatter(
                    *xy[idx[foreground]].T,
                    s=size,
                    linewidths=0,
                    rasterized=True,
                    c=[colors[v] for v in shown[foreground]],
                )
                if labels:
                    visible = set(shown)
                    label_points(
                        axis,
                        [
                            (*np.median(xy[idx[shown.to_numpy() == k]], axis=0), k)
                            for k in active
                            if k in visible
                        ],
                    )
        if feature is not None:
            row[-1].figure.colorbar(points, ax=row, shrink=0.62, pad=0.02, label=str(feature))
        else:
            handles = [
                Line2D([], [], ls="", marker="o", color=colors[g], label=str(g)) for g in active
            ]
            row[-1].legend(
                handles=handles, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False
            )
    return finish_plot(
        axes[0] if len(axes) == 1 else axes,
        filename=filename,
        outdir=outdir,
        formats=formats,
        dpi=dpi,
        show=show,
    )


def feature_distribution(
    data,
    features,
    *,
    groupby="cell_type",
    kind="violin",
    style=None,
    layer=None,
    mod="gex",
    palette=None,
    ncols=3,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Show cell-level expression or numeric metadata without condition testing."""
    if style is not None:
        from ._reference import feature_stat

        return feature_stat(
            data,
            features,
            groupby=groupby,
            kind=kind,
            layer=layer,
            mod=mod,
            palette=palette,
            style=style,
            ax=ax,
            filename=filename,
            outdir=outdir,
            formats=formats,
            dpi=dpi,
            show=show,
        )
    if kind not in {"violin", "box", "ridge", "stacked_violin"}:
        raise ValueError("kind must be violin, box, ridge or stacked_violin")
    adata = modality(data, mod)
    rows = names(features)
    series = adata.obs[groupby]
    groups = _observed(series)
    colors = obs_colors(adata, groupby, palette)
    stacked = kind == "stacked_violin"
    axes = panels(
        len(rows),
        1 if stacked else ncols,
        size=(max(4, len(groups) * 0.6), 1.7 if stacked else 3.2),
        ax=ax,
    )
    for axis, feature in zip(axes, rows):
        values = feature_values(adata, feature, layer)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite values for {feature}")
        for i, k in enumerate(groups):
            v = values[series.eq(k).to_numpy(dtype=bool)]
            if kind == "box":
                axis.boxplot(
                    v,
                    positions=[i],
                    widths=0.65,
                    patch_artist=True,
                    boxprops={"facecolor": colors[k], "alpha": 0.75},
                    medianprops={"color": "black"},
                    flierprops={"markersize": 2},
                )
            elif kind == "ridge":
                from scipy.stats import gaussian_kde

                if np.ptp(v) > 0:
                    x = np.linspace(v.min(), v.max(), 150)
                    density = gaussian_kde(v)(x)
                    axis.fill_between(
                        x, i, i + 0.94 * density / density.max(), color=colors[k], alpha=0.88
                    )
                else:
                    axis.vlines(v[0], i, i + 0.7, color=colors[k])
            else:
                if np.ptp(v) > 0:
                    body = axis.violinplot(v, positions=[i], widths=0.9, showextrema=False)[
                        "bodies"
                    ][0]
                    body.set_facecolor(colors[k])
                    body.set_alpha(0.85)
                axis.hlines(np.median(v), i - 0.22, i + 0.22, color="#29374B", lw=1.2)
        if kind == "ridge":
            axis.set_yticks(range(len(groups)), groups)
        else:
            axis.set_xticks(range(len(groups)), groups, rotation=30, ha="right")
            if stacked and axis != axes[-1]:
                axis.tick_params(labelbottom=False)
        clean(axis, feature)
    return finish_plot(
        axes[0] if len(axes) == 1 else axes,
        filename=filename,
        outdir=outdir,
        formats=formats,
        dpi=dpi,
        show=show,
    )


def group_heatmap(
    data,
    features=None,
    *,
    markers=None,
    top_n=5,
    groupby="cell_type",
    sample_col=None,
    annotations=(),
    layer=None,
    standardize=True,
    style=None,
    normalize=False,
    limit=1,
    palette=None,
    mod="gex",
    cmap=None,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Mean expression per group or group × sample, optionally with metadata tracks.

    Supply features, a mapping of marker blocks, or a ranked marker table.
    Missing combinations stay masked. No normalization is performed implicitly.
    Multiple grouping columns, normalization, a palette or a custom limit
    select aligned panels with a flat feature list and per-gene z scores.
    """
    import warnings
    from collections.abc import Mapping

    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch

    adata = modality(data, mod)
    if (
        style is not None
        or normalize
        or palette is not None
        or limit != 1
        or isinstance(groupby, (list, tuple))
    ):
        from ._reference_matrix import grouped

        if (
            features is None
            or markers is not None
            or sample_col
            or annotations
            or ax is not None
            or not standardize
            or isinstance(features, Mapping)
        ):
            raise ValueError(
                "Reference panels require a flat feature list, standardization and a new figure"
            )
        result = grouped(
            adata,
            features,
            groupby=groupby,
            layer=layer,
            style="scp" if style is None else style,
            normalize=normalize,
            limit=limit,
            palette=palette,
            cmap=cmap or DIVERGING,
        )
        return finish_plot(
            result, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show
        )
    if (features is None) == (markers is None):
        raise ValueError("Supply either features or markers")
    if markers is not None:
        if top_n < 1:
            raise ValueError("top_n must be positive")
        features = {
            k: t.gene.drop_duplicates().head(top_n).tolist()
            for k, t in markers.groupby("group", observed=True, sort=False)
        }
    if not isinstance(features, Mapping):
        features = {"": names(features)}
    blocks = {}
    for k, values in features.items():
        for gene in names(values):
            blocks.setdefault(gene, k)
    missing = [g for g in blocks if g not in adata.var_names]
    genes = [g for g in blocks if g not in missing]
    if not genes:
        raise ValueError("None of the requested genes is present")
    if missing:
        warnings.warn(f"Missing features: {missing}", stacklevel=2)
    obs = adata.obs
    if groupby == sample_col:
        raise ValueError("Use distinct sample and group keys")
    keys = [groupby] + ([sample_col] if sample_col else [])
    columns = pd.MultiIndex.from_product([_observed(obs[k]) for k in keys], names=keys)
    codes = columns.get_indexer(pd.MultiIndex.from_frame(obs[keys]))
    n = np.bincount(codes, minlength=len(columns))
    weights = sparse.csr_matrix(
        (1 / n[codes], (codes, np.arange(len(codes)))), shape=(len(n), len(codes))
    )
    matrix = adata.X if layer is None else adata.layers[layer]
    means = weights @ matrix[:, adata.var_names.get_indexer(genes)]
    means = (means.toarray() if sparse.issparse(means) else np.asarray(means)).T
    means[:, n == 0] = np.nan
    raw = pd.DataFrame(means, index=genes, columns=columns)
    shown = raw
    if standardize:
        shown = raw.sub(raw.mean(axis=1), axis=0).div(raw.std(axis=1, ddof=0).replace(0, 1), axis=0)
    tracks = {}
    for key in [annotations] if isinstance(annotations, str) else annotations:
        unit = key if key in keys else sample_col or groupby
        meta = obs[[unit, key]].drop_duplicates() if key != unit else obs[[unit]].drop_duplicates()
        if meta[unit].duplicated().any() or meta[key].isna().any():
            raise ValueError(f"{key} must be constant and nonmissing within {unit}")
        tracks[key] = columns.get_level_values(unit).map(dict(zip(meta[unit], meta[key])))
    axis = matrix_plot(
        shown,
        ax,
        cmap or (DIVERGING if standardize else "YlOrRd"),
        "Row z-score" if standardize else "Mean",
        center=standardize,
    )
    axis.set_xticks(
        range(len(columns)), [" · ".join(map(str, c)) for c in columns], rotation=55, ha="right"
    )
    axis.set_yticks(
        range(len(genes)), [f"{blocks[g]}  ·  {g}" if blocks[g] != "" else g for g in genes]
    )
    for i in range(1, len(columns)):
        if columns[i][0] != columns[i - 1][0] and sample_col:
            axis.axvline(i - 0.5, lw=1.5, color="white")
    for i in range(1, len(genes)):
        if blocks[genes[i]] != blocks[genes[i - 1]]:
            axis.axhline(i - 0.5, lw=2, color="white")
    handles = []
    for j, (key, track) in enumerate(tracks.items()):
        colors = obs_colors(adata, key)
        strip = axis.inset_axes([0, 1.01 + j * 0.065, 1, 0.052])
        strip.imshow([[to_rgba(colors[x]) for x in track]], aspect="auto", interpolation="nearest")
        strip.set_axis_off()
        strip.text(-0.02, 0.5, key, transform=strip.transAxes, ha="right", va="center", fontsize=8)
        handles += [Patch(color=colors[x], label=f"{key} · {x}") for x in track.unique()]
    if handles:
        axis.legend(
            handles=handles,
            bbox_to_anchor=(0.5, 1.03 + 0.065 * len(tracks)),
            loc="lower center",
            frameon=False,
            fontsize=8,
            ncols=min(3, len(handles)),
        )
    axis.cellscope_means = raw
    axis.cellscope_counts = pd.Series(n, index=columns)
    axis.cellscope_missing = missing
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)
