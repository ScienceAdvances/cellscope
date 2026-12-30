"""Cell and feature panels following the SCP and scop plotting conventions."""

import numpy as np
import pandas as pd
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, PercentFormatter

from .._core import modality
from ..tl._summaries import feature_values, names
from ._axes import embedding_axes, validate_axes
from ._output import finish_plot
from ._style import palette as color_map


def ordered(s):
    if isinstance(s.dtype, pd.CategoricalDtype):
        return list(s.cat.remove_unused_categories().cat.categories)
    return list(s.dropna().unique())


def colors_for(levels, style, palette):
    if style not in ("scp", "scop"):
        raise ValueError("Use style='scp' or 'scop'")
    return color_map(levels, style if palette is None else palette)


def boxed(ax):
    ax.grid(False)
    ax.tick_params(width=0.6, length=2.5, labelsize=11.2, pad=2.5, colors="black")
    for side in ax.spines.values():
        side.set(visible=True, color="black", linewidth=0.85)


def legend(ax, title, colors, *, counts=None, numbers=False, points=False, offset=1.0):
    labels = []
    handles = []
    for i, (key, c) in enumerate(colors.items(), 1):
        text = f"{key}({counts[key]})" if counts is not None else str(key)
        labels.append(f"{i}: {text}" if numbers else text)
        handles.append(
            Line2D([], [], marker="o", lw=0, markersize=9.5, markeredgewidth=0, color=c)
            if points
            else Patch(facecolor=c, edgecolor="black", lw=0.75)
        )
    return ax.legend(
        handles,
        labels,
        title=title,
        alignment="left",
        loc="center left",
        bbox_to_anchor=(offset, 0.5),
        frameon=False,
        fontsize=10.5,
        title_fontsize=12,
        labelspacing=0.12 if points else 0.08,
        handlelength=0.96,
        handleheight=0.96,
        handletextpad=0.45,
        borderaxespad=1.07,
        borderpad=0,
    )


def _scale(ax, artist):
    cax = ax.inset_axes([1.067, 0.396, 0.041, 0.208])
    cb = ax.figure.colorbar(artist, cax=cax)
    cb.locator = MaxNLocator(nbins=5 if artist.get_clim()[0] >= 0 else 4, steps=[1, 2, 3, 5, 10])
    cb.update_ticks()
    cax.tick_params(direction="in", length=2, width=0.6, pad=4, labelsize=10)
    return cb


def cell_dim(
    data,
    *,
    color,
    basis="umap",
    layer=None,
    mod="gex",
    palette=None,
    cmap="Spectral_r",
    size=5.8,
    cutoff=0.0,
    quantiles=(0, 0.99),
    labels=None,
    frameon=True,
    axis_length=0.16,
    axis_origin=(0.0, 0.0),
    dim1label=None,
    dim2label=None,
    style=None,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Draw an existing embedding. Use labels='number' or 'name' for cluster medians.

    Use frameon=True for full axes or False for lower-left arrows. The origin
    and length are fractions of the panel. Choose colors separately with palette.
    The older style keyword is accepted as a palette fallback.

    Numeric values above cutoff appear in ascending order over grey background cells.
    The positive count always uses values above zero, independent of display cutoff.
    """
    from matplotlib import pyplot as plt

    validate_axes(axis_origin, axis_length)
    a = modality(data, mod)
    key = basis if basis in a.obsm else "X_" + basis
    xy = np.asarray(a.obsm[key], dtype=float)
    if not len(xy) or xy.ndim != 2 or xy.shape[1] < 2 or not np.isfinite(xy[:, :2]).all():
        raise ValueError("Expected two finite embedding dimensions")
    xy = xy[:, :2]
    if not 0 <= quantiles[0] < quantiles[1] <= 1:
        raise ValueError("Use increasing quantiles between zero and one")
    if labels not in (None, "name", "number"):
        raise ValueError("Use labels='name' or 'number'")
    if style is not None and style not in ("scp", "scop"):
        raise ValueError("Use style='scp' or 'scop'")
    vals = (
        a.obs[color]
        if color in a.obs
        else pd.Series(feature_values(a, color, layer), index=a.obs_names)
    )
    numeric = pd.api.types.is_numeric_dtype(vals) and not pd.api.types.is_bool_dtype(vals)
    if vals.isna().all():
        raise ValueError("No observed values for color")
    if numeric and labels:
        raise ValueError("Cluster labels require a categorical annotation")
    if ax is None:
        fig = plt.figure(figsize=(7, 4.33))
        if frameon:
            bounds = (
                [0.252, 0.116, 0.466, 0.755]
                if numeric
                else [0.15 if labels != "number" else 0.135, 0.116, 0.505, 0.82]
            )
        else:
            bounds = [0.245, 0.06, 0.50, 0.815] if numeric else [0.12, 0.06, 0.558, 0.9]
        ax = fig.add_axes(bounds)
    pre = basis.removeprefix("X_")
    xlab = pre + "_1" if dim1label is None else dim1label
    ylab = pre + "_2" if dim2label is None else dim2label
    boxed(ax)
    if numeric:
        v = vals.to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(v) & (v > cutoff)
        ax.scatter(*xy[~valid].T, c="#CCCCCC", s=size, linewidths=0, rasterized=len(a) > 5000)
        ix = np.flatnonzero(valid)
        ix = ix[np.argsort(v[ix], kind="stable")]
        if len(ix):
            lo, hi = np.quantile(v[ix], quantiles)
            if lo == hi:
                lo, hi = v[ix].min(), v[ix].max()
            artist = ax.scatter(
                *xy[ix].T,
                c=v[ix],
                vmin=lo,
                vmax=hi,
                cmap=cmap,
                s=size,
                linewidths=0,
                rasterized=len(a) > 5000,
            )
            _scale(ax, artist)
        positive = (v > 0) & np.isfinite(v)
        ax.set_title(str(color), fontsize=11.5, pad=5)
        text = f"nPos:{positive.sum()}, {positive.mean():.1%}"
        offset = 23
    else:
        levels = ordered(vals)
        colors = colors_for(levels, style or "scp", palette)
        ax.scatter(
            *xy.T,
            c=[colors.get(v, "#CCCCCC") for v in vals],
            s=size,
            linewidths=0,
            rasterized=len(a) > 5000,
        )
        legend(
            ax,
            str(color) + ":",
            colors,
            counts=vals.value_counts() if frameon else None,
            numbers=labels == "number",
            points=True,
        )
        text = f"nCells:{a.n_obs}"
        offset = 6
        if labels:
            for i, k in enumerate(levels, 1):
                center = np.median(xy[vals.eq(k).fillna(False).to_numpy(dtype=bool)], axis=0)
                ax.text(
                    *center,
                    str(i) if labels == "number" else str(k),
                    fontsize=10.5,
                    ha="center",
                    va="center",
                    color="white",
                    path_effects=[pe.withStroke(linewidth=1.65, foreground="black")],
                )
    ax.margins(0.05)
    embedding_axes(
        ax,
        frameon,
        axis_origin,
        axis_length,
        xlab,
        ylab,
        fontsize=11,
        linewidth=1.15,
        label_pad=3.25,
        arrow_scale=None,
    )
    if frameon:
        ax.xaxis.label.set_fontsize(12)
        ax.yaxis.label.set_fontsize(12)
        for dim in (ax.xaxis, ax.yaxis):
            dim.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
            loc = dim.get_majorticklocs()
            if len(loc) > 1 and not np.isclose(loc[1] - loc[0], round(loc[1] - loc[0])):
                dim.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.annotate(
            text,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(3, offset),
            textcoords="offset points",
            fontsize=12,
        )
    ax.cellscope_table = pd.DataFrame(
        {"x": xy[:, 0], "y": xy[:, 1], "value": vals}, index=a.obs_names
    )
    return finish_plot(ax, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def cell_stat(
    data,
    *,
    stat,
    groupby=None,
    kind="percent",
    background=None,
    label=True,
    style="scp",
    palette=None,
    mod="gex",
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Compare compositions or dodged counts. Background groups must be nested."""
    from matplotlib import pyplot as plt

    obs = modality(data, mod).obs
    if kind not in ("percent", "count"):
        raise ValueError("Select percent or count")
    if background and not groupby:
        raise ValueError("Background annotation requires groupby")
    keys = names([k for k in (groupby, stat, background) if k is not None])
    vals = obs[keys].dropna()
    if vals.empty:
        raise ValueError("No complete observations")
    index = vals[groupby] if groupby else pd.Series("All", index=vals.index)
    rows, cols = ordered(index), ordered(vals[stat])
    counts = pd.crosstab(index, vals[stat]).reindex(index=rows, columns=cols, fill_value=0)
    percent = kind == "percent"
    table = counts.div(counts.sum(axis=1), axis=0) if percent else counts
    colors = colors_for(cols, style, palette)
    if background:
        bg = vals.groupby(groupby, observed=True)[background]
        if bg.nunique().gt(1).any():
            raise ValueError("Each group must have one background category")
        bg_colors = colors_for(ordered(vals[background]), style, None)
        bg_keys = bg.first().reindex(rows)
    if ax is None:
        fig = plt.figure(figsize=(7, 4.33))
        ax = fig.add_axes(
            ([0.112, 0.29, 0.75, 0.636] if percent else [0.092, 0.29, 0.777, 0.636])
            if groupby
            else [0.112, 0.117, 0.75, 0.816]
        )
    boxed(ax)
    ax.set_axisbelow(True)
    ax.grid(axis="y", ls=(0, (5, 5)), color=".75", lw=0.65)
    bottom = np.zeros(len(rows))
    x = np.arange(len(rows))
    ymax = 1 if percent else max(1, float(table.to_numpy().max()) * 1.1)
    for i in x:
        if background:
            ax.axvspan(
                i - 0.5, i + 0.5, color=bg_colors[bg_keys.iloc[i]], alpha=0.2, ec="none", zorder=-1
            )
        elif not percent and i % 2:
            ax.axvspan(i - 0.5, i + 0.5, color="#f7f7f7", zorder=-1)
    for j, k in enumerate(reversed(cols) if percent else cols):
        width = 0.8 if percent else 0.8 / len(cols)
        xpos = x if percent else x + width * (j - (len(cols) - 1) / 2)
        v = table[k].to_numpy()
        ax.bar(
            xpos, v, width=width, bottom=bottom, color=colors[k], linewidth=0.8, edgecolor="black"
        )
        if label:
            for i, y in enumerate(v):
                if y == 0 and percent:
                    continue
                text = f"{100 * y:.1f}".removesuffix(".0") + "%" if percent else str(int(y))
                pos = bottom[i] + y / 2 if percent else y
                t = ax.text(
                    xpos[i],
                    np.clip(pos, 0.027 * ymax, 0.973 * ymax),
                    text,
                    va="center",
                    ha="center",
                    fontsize=8.4,
                    clip_on=True,
                )
                t.set_path_effects([pe.withStroke(linewidth=1.15, foreground="white")])
        if percent:
            bottom += v
    margin = 0.4 if percent else 0.6
    ax.set(xlim=(-margin, len(rows) - 1 + margin), ylim=(0, ymax))
    ax.set_xticks(x, rows if groupby else [""], rotation=45, ha="right", rotation_mode="anchor")
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_yticks(np.arange(5) / 4)
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, steps=[1, 2, 2.5, 5, 10]))
    ax.set_ylabel("Percentage" if percent else "Count", fontsize=12)
    ax.set_xlabel(groupby or "", fontsize=12)
    legend(ax, stat + ":", colors)
    ax.cellscope_table = table
    ax.cellscope_counts = counts
    return finish_plot(ax, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def _kde(v, x, bw=None):
    """Gaussian kernel with the normal-reference bandwidth and bounded working memory."""
    if bw is None:
        spread = np.std(v, ddof=1) if len(v) > 1 else 0.0
        iqr = np.ptp(np.quantile(v, [0.25, 0.75]))
        bw = 0.9 * (min(spread, iqr / 1.34) or spread or abs(v[0]) or 1) * len(v) ** (-0.2)
    # Bin observations on a fine grid for large cell sets.
    if len(v) > 4096:
        hist, edges = np.histogram(v, bins=1024)
        v = (edges[1:] + edges[:-1]) * 0.5
    else:
        hist = np.ones(len(v))
    return (
        np.exp(-0.5 * ((x[:, None] - v) / bw) ** 2) @ hist / (hist.sum() * bw * np.sqrt(2 * np.pi))
    )


def _samples(a, feature, layer, groupby):
    vals = feature_values(a, feature, layer)
    groups = a.obs[groupby]
    parts = {}
    for group in ordered(groups):
        use = groups.eq(group).fillna(False).to_numpy(dtype=bool) & np.isfinite(vals)
        if use.any():
            parts[group] = vals[use]
    if not parts:
        raise ValueError(f"No finite observations for {feature}")
    return parts


def _ridges(ax, parts, colors, groupby, feature, style):
    lo = min(v.min() for v in parts.values())
    hi = max(v.max() for v in parts.values())
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    x = np.linspace(lo, hi, 512)
    bw = (
        np.mean(
            [
                0.9
                * (
                    min(np.std(v, ddof=1), np.ptp(np.quantile(v, [0.25, 0.75])) / 1.34)
                    or np.std(v, ddof=1)
                    or 1
                )
                * len(v) ** (-0.2)
                for v in parts.values()
                if len(v) > 1
            ]
        )
        if any(len(v) > 1 for v in parts.values())
        else 1.0
    )
    curves = np.array([_kde(v, x, bw) for v in parts.values()])
    curves /= curves.max()
    y = np.arange(len(parts))[::-1]
    for i, key in enumerate(parts):
        line = y[i] + curves[i] * 1.5
        ax.fill_between(
            x, y[i], line, color=colors[key], zorder=i + 1, alpha=1 if style == "scp" else 0.88
        )
        ax.plot(
            x,
            line,
            color="black" if style == "scp" else "#666666",
            lw=0.85 if style == "scp" else 0.45,
            zorder=i + 1,
        )
    ax.set_yticks(y, list(parts))
    ax.set(xlim=(lo, hi), ylim=(-0.03, len(parts) - 1 + max(0.35, curves[0].max() * 1.5 + 0.025)))
    ax.set_ylabel(groupby, fontsize=12)
    if style == "scop":
        ax.grid(axis="x", color="#e7edf1", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.15, len(parts) + 0.65)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel(feature, fontsize=12)
    legend(ax, groupby + (":" if style == "scp" else ""), colors, offset=1.014)


def feature_stat(
    data,
    features,
    *,
    groupby,
    kind="violin",
    layer=None,
    style="scp",
    palette=None,
    mod="gex",
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Violin, box, ridge or binned dot distributions of genes and numeric metadata.

    Boxes show quartiles, the median and whiskers within 1.5 IQR. Dot area
    represents bin membership. No expression transformation is implicit.
    """
    from matplotlib import pyplot as plt

    a = modality(data, mod)
    features = names(features)
    if kind not in {"violin", "box", "ridge", "dot"}:
        raise ValueError("Select violin, box, ridge or dot")
    groups = ordered(a.obs[groupby])
    colors = colors_for(groups, style, palette)
    if ax is None:
        ridge = kind == "ridge"
        width = max(
            7 if ridge else 3.5,
            2.35 + 0.15 * len(groups) + 0.043 * max((len(str(k)) - 13 for k in groups), default=0),
        )
        fig = plt.figure(figsize=(width * len(features), max(4.33, 1.6 + 0.27 * len(groups))))
        axes = []
        for i in range(len(features)):
            if ridge:
                left, base, w, h = 0.203, 0.112, 0.562, 0.86
            else:
                left, base, w, h = 0.21, 0.29, 0.355, 0.61
                w = max(w, 1 - left - 1.53 / width)
            axes.append(fig.add_axes([(i + left) / len(features), base, w / len(features), h]))
    else:
        axes = np.asarray(ax).reshape(-1).tolist()
        if len(axes) != len(features):
            raise ValueError("Supply one axes per feature")
    for axis, feature in zip(axes, features):
        boxed(axis)
        parts = _samples(a, feature, layer, groupby)
        used = {k: colors[k] for k in parts}
        axis.cellscope_table = (
            pd.DataFrame({k: pd.Series(v) for k, v in parts.items()}).describe().T
        )
        if kind == "ridge":
            _ridges(axis, parts, used, groupby, feature, style)
            continue
        low = min(v.min() for v in parts.values())
        high = max(v.max() for v in parts.values())
        span = high - low or 1
        if kind == "dot":
            # scop ExpressionStatPlot uses 15 boundaries and right-closed bins.
            edges = np.linspace(low, high, 15) if low < high else np.array([low, high])
            bins = np.array(
                [
                    np.bincount(
                        np.searchsorted(edges[1:-1], v, side="left"), minlength=len(edges) - 1
                    )
                    for v in parts.values()
                ]
            )
            maximum = bins.max()

            area_per_cell = 12.5**2 / maximum

            axis.cellscope_bins = pd.DataFrame(
                bins, index=list(parts), columns=(edges[1:] + edges[:-1]) / 2
            )
        axis.grid(axis="y", color=".8", lw=0.5, ls=(0, (4, 5)))
        axis.set_axisbelow(True)
        for i, (k, v) in enumerate(parts.items()):
            if i % 2:
                axis.axvspan(i - 0.5, i + 0.5, fc="#F7F7F7", zorder=-1)
            if kind == "dot":
                keep = bins[i] > 0
                axis.scatter(
                    np.full(keep.sum(), i),
                    axis.cellscope_bins.columns[keep],
                    s=area_per_cell * bins[i, keep],
                    color=colors[k],
                    edgecolors="black",
                    linewidths=0.6,
                )
            elif kind == "violin":
                y = np.linspace(v.min(), v.max(), 256)
                density = _kde(v, y)
                width = 0.44 * density / density.max()
                axis.fill_betweenx(y, i - width, i + width, fc=colors[k], ec="#333333", lw=0.85)
            else:
                width = 0.10 if style == "scop" else 0.76
                axis.boxplot(
                    v,
                    positions=[i],
                    widths=width,
                    patch_artist=True,
                    manage_ticks=False,
                    showcaps=False,
                    showfliers=False,
                    boxprops={"facecolor": colors[k], "edgecolor": "black", "lw": 0.85},
                    medianprops={"color": "black", "lw": 1.4},
                    whiskerprops={"lw": 0.9},
                )
                axis.scatter(i, np.median(v), s=13, fc="white", ec="black", lw=0.75, zorder=5)
        axis.set_xlim(-0.55, len(parts) - 0.45)
        axis.set_ylim(low - 0.05 * span, high + 0.05 * span)
        axis.set_xticks(
            np.arange(len(parts)), list(parts), rotation=45, ha="right", rotation_mode="anchor"
        )
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        axis.set_ylabel("Expression level", fontsize=12)
        axis.set_xlabel(groupby, fontsize=12)
        axis.tick_params(axis="x", labelsize=min(11.2, 84 / len(parts)))
        axis.set_title(feature, fontsize=11.5, pad=4)
        leg = legend(axis, groupby + ":", used, points=kind == "dot", offset=1.042)
        if kind == "dot":
            leg.set_bbox_to_anchor((1, 0.70))
            axis.add_artist(leg)
            # Use the same count intervals for panels with the same group sizes.
            ticks = MaxNLocator(nbins=6, steps=[1, 2, 5, 10], integer=True).tick_values(
                0, max(map(len, parts.values()))
            )
            ticks = ticks[(ticks > 0) & (ticks <= maximum)]
            if not len(ticks):
                ticks = [maximum]
            handles = [
                axis.scatter(
                    [],
                    [],
                    s=area_per_cell * n,
                    c=".3",
                    edgecolors="black",
                    linewidths=0.6,
                    label=f"{n:g}",
                )
                for n in ticks
            ]
            axis.legend(
                handles=handles,
                title="Count",
                frameon=False,
                bbox_to_anchor=(1, 0.2),
                loc="center left",
                alignment="left",
                handletextpad=0.2,
                labelspacing=0.15,
            )
    return finish_plot(
        axes[0] if len(axes) == 1 else axes,
        filename=filename,
        outdir=outdir,
        formats=formats,
        dpi=dpi,
        show=show,
    )


def cell_density(data, features, *, groupby, **kwargs):
    """Draw overlapping group densities for one or more features."""
    return feature_stat(data, features, groupby=groupby, kind="ridge", **kwargs)


def feature_cor(
    data,
    features,
    *,
    groupby,
    layer=None,
    style="scp",
    palette=None,
    mod="gex",
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Pairwise Pearson correlations, least-squares fits and group distributions.

    The matrix uses the same complete cases in every panel. The coefficients
    summarize cells and do not account for biological replicates.
    """
    from matplotlib import pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from scipy.stats import pearsonr

    a = modality(data, mod)
    genes = names(features)
    n = len(genes)
    if n < 2:
        raise ValueError("Supply at least two features")
    values = np.column_stack([feature_values(a, key, layer) for key in genes])
    valid = np.isfinite(values).all(axis=1) & a.obs[groupby].notna().to_numpy()
    groups = a.obs[groupby].iloc[np.flatnonzero(valid)]
    x = values[valid]
    if len(x) < 3 or (np.ptp(x, axis=0) == 0).any():
        raise ValueError("Correlation requires variable features and at least three complete cells")
    colors = colors_for(ordered(groups), style, palette)
    c = [colors[k] for k in groups]
    coefs = np.corrcoef(x, rowvar=False)
    mapping = ScalarMappable(norm=Normalize(-1, 1), cmap="RdBu_r")
    side = max(3.8, n * 0.63)
    w, h = side + 3.22, side + 0.70
    fig, axes = plt.subplots(n, n, squeeze=False, figsize=(w, h))
    fig.subplots_adjust(
        left=0.57 / w,
        right=(0.57 + side) / w,
        bottom=0.50 / h,
        top=1 - 0.12 / h,
        wspace=0.12,
        hspace=0.12,
    )
    for i, yname in enumerate(genes):
        for j, xname in enumerate(genes):
            axis = axes[i, j]
            boxed(axis)
            axis.tick_params(labelsize=8, length=2)
            if i == j:
                for k, (group, color) in enumerate(colors.items()):
                    v = x[groups.eq(group).to_numpy(dtype=bool), i]
                    y = np.linspace(v.min(), v.max(), 128)
                    density = _kde(v, y)
                    spread = density / density.max() * 0.42
                    axis.fill_betweenx(y, k - spread, k + spread, fc=color, ec="black", lw=0.6)
                axis.set(xticks=[], yticks=[])
            elif i < j:
                r = coefs[i, j]
                axis.set_facecolor(mapping.to_rgba(r))
                axis.set(xticks=[], yticks=[])
                fs = min(9, side * 65 / n / (0.63 * max(len(xname), len(yname), 8)))
                axis.text(
                    0.5,
                    0.5,
                    f"{xname}\n{yname}\nr = {r:.3f}",
                    ha="center",
                    va="center",
                    weight="bold",
                    fontsize=fs,
                    linespacing=1.45,
                    transform=axis.transAxes,
                    path_effects=[pe.withStroke(linewidth=1.2, foreground="white")],
                )
            else:
                xx, yy = x[:, j], x[:, i]
                axis.scatter(xx, yy, c=c, s=4, linewidths=0, alpha=0.82, rasterized=True)
                slope, intercept = np.polyfit(xx, yy, 1)
                ends = np.array([xx.min(), xx.max()])
                axis.plot(ends, ends * slope + intercept, c="red", lw=1.65)
                pval = pearsonr(xx, yy).pvalue
                axis.text(
                    0.50,
                    0.80,
                    f"$R^2$={coefs[i, j] ** 2:.2g}\n$p$={pval:.1g}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    linespacing=1.05,
                    transform=axis.transAxes,
                    path_effects=[pe.withStroke(linewidth=1.3, foreground="white")],
                )
                axis.xaxis.set_major_locator(MaxNLocator(nbins=2))
                axis.yaxis.set_major_locator(MaxNLocator(nbins=2))
                axis.tick_params(
                    labelbottom=i == n - 1, labelleft=j == 0, bottom=i == n - 1, left=j == 0
                )
            if i == n - 1:
                axis.set_xlabel(xname, fontsize=10)
            if j == 0:
                axis.set_ylabel(yname, fontsize=10)
    bar = fig.add_axes([(side + 0.74) / w, 0.46, 0.14 / w, 0.69 / h])
    fig.colorbar(mapping, cax=bar, ticks=[-1, 0, 1])
    bar.set_title("Correlation", fontsize=10, loc="left")
    bar.tick_params(labelsize=9, direction="in", length=2)
    fig.legend(
        handles=[Patch(fc=c, label=str(k), ec="black", lw=0.7) for k, c in colors.items()],
        title=groupby + ":",
        loc="center left",
        alignment="left",
        frameon=False,
        bbox_to_anchor=((side + 1.67) / w, 0.535),
        fontsize=9.5,
        title_fontsize=11,
        handletextpad=0.3,
        labelspacing=0.08,
        handlelength=1,
        handleheight=1,
    )
    axes[0, 0].cellscope_table = pd.DataFrame(coefs, index=genes, columns=genes)
    return finish_plot(axes, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)
