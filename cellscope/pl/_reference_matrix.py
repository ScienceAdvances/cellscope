"""Annotation tracks and expression contrasts in the SCP and scop layouts."""

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy import sparse

from .._core import modality
from ..tl._summaries import names
from ._output import finish_plot
from ._reference import colors_for, ordered


def grouped(
    adata,
    genes,
    *,
    groupby,
    layer=None,
    normalize=True,
    limit=1,
    palette=None,
    style="scp",
    cmap="RdBu_r",
):
    """Compare groups across annotations with aligned genes and per-panel row z scores."""
    from matplotlib import pyplot as plt

    groups = names(groupby)
    genes = names(genes)
    if limit <= 0 or not adata.var_names.is_unique:
        raise ValueError("Use a positive limit and unique gene names")
    x = _expression(adata, genes, layer, normalize)
    levels = [ordered(adata.obs[key]) for key in groups]
    widths = [len(level) for level in levels]
    if min(widths) < 1:
        raise ValueError("Each annotation must have at least one group")
    w = max(7, 2.8 + 0.32 * sum(widths))
    h = max(4.33, 0.9 + 0.27 * len(genes), 1.32 + 0.16 * sum(widths) + 0.29 * len(groups))
    gap = 0.075
    left = max(0.88, max(map(len, map(str, genes))) * 0.085 + 0.26)
    right = max(1.84, 0.62 + 0.077 * max(len(str(k)) for g in levels for k in g))
    w = max(w, left + right + 0.18 * sum(widths) + gap * len(groups))
    fig = plt.figure(figsize=(w, h))
    step = (w - left - right - gap * (len(groups) - 1)) / sum(widths)
    if step <= 0:
        raise ValueError("Shorten the gene or category names")
    axes = []
    legends = []
    for key, keys in zip(groups, levels):
        width = step * len(keys)
        ax = fig.add_axes([left / w, 0.14 / h, width / w, (h - 0.75) / h])
        axes.append(ax)
        means = pd.DataFrame(
            {
                k: np.asarray(
                    x[adata.obs[key].eq(k).fillna(False).to_numpy(dtype=bool)].mean(0)
                ).ravel()
                for k in keys
            },
            index=genes,
        )
        shown = means.sub(means.mean(axis=1), axis=0).div(
            means.std(axis=1).replace(0, 1).fillna(1), axis=0
        )
        im = ax.imshow(
            shown,
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_xticks([])
        if len(axes) == 1:
            ax.set_yticks(range(len(genes)), genes, fontsize=9.5)
        else:
            ax.set_yticks([])
        ax.tick_params(axis="y", length=11, width=0.7)
        ax.cellscope_table = means
        ax.cellscope_means = means
        header = fig.add_axes([left / w, (h - 0.57) / h, width / w, 0.19 / h])
        header.set(xlim=(0, len(keys)), ylim=(0, 1), xticks=[], yticks=[])
        header.set_title(key, fontsize=12, pad=7)
        colors = colors_for(keys, style, palette)
        for j, c in enumerate(colors.values()):
            header.add_patch(Rectangle((j, 0), 1, 1, fc=c, ec="black", lw=0.65))
        legends.append((key, colors))
        left += width + gap
    _guides(fig, im, legends, left, limit, normalize, layer, h - 1.57)
    return axes[0] if len(axes) == 1 else axes


def _expression(adata, genes, layer, normalize):
    indices = adata.var_names.get_indexer(genes)
    if min(indices) < 0:
        raise KeyError("Unknown gene")
    full = adata.X if layer is None else adata.layers[layer]
    x = full[:, indices]
    values = full.data if sparse.issparse(full) else full
    if not np.isfinite(values).all():
        raise ValueError("Expected finite expression")
    if normalize:
        if (values < 0).any():
            raise ValueError("Library normalization requires nonnegative counts")

        totals = np.asarray(full.sum(1), dtype=float).ravel()
        factors = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
        x = (sparse.diags(factors) @ x).tocsr() if sparse.issparse(x) else x * factors[:, None]
    return x


def _guides(fig, im, legends, left, limit, normalize, layer, base):
    w, h = fig.get_size_inches()
    bar = fig.add_axes([left / w, base / h, 0.15 / w, 0.78 / h])
    fig.colorbar(im, cax=bar, ticks=np.linspace(-limit, limit, 5), format="%g")
    bar.tick_params(labelsize=8, direction="in", length=2, pad=3)
    bar.set_title(
        "zscore(norm. counts)" if normalize else "zscore(" + str(layer or "X") + ")",
        fontsize=8.7,
        loc="left",
        weight="bold",
    )
    y = base - 0.20
    for key, colors in legends:
        fig.text(left / w, y / h, key, weight="bold", fontsize=9, va="center")
        y -= 0.19
        for group, c in colors.items():
            fig.add_artist(
                Rectangle(
                    (left / w, (y - 0.075) / h),
                    0.15 / w,
                    0.15 / h,
                    transform=fig.transFigure,
                    fc=c,
                    ec="black",
                    lw=0.6,
                )
            )
            fig.text((left + 0.18) / w, y / h, str(group), va="center", fontsize=9)
            y -= 0.155
        y -= 0.15


def feature_heatmap(
    data,
    features,
    *,
    groupby,
    split_by=None,
    mod="gex",
    layer=None,
    normalize=False,
    style="scp",
    max_cells=100,
    random_state=0,
    palette=None,
    split_palette="Dark2",
    limit=1,
    cmap="RdBu_r",
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Show individual cells with one or two annotation strips above the matrix.

    Uniformly subsample each primary group before ordering by the split column.
    Supply an ordered list of genes. Rows are standardized across displayed cells.
    """
    from matplotlib import pyplot as plt

    a = modality(data, mod)
    genes = names(features)
    if limit <= 0 or (max_cells is not None and (not isinstance(max_cells, int) or max_cells < 1)):
        raise ValueError("Use positive limit and max_cells, or max_cells=None")
    keys = names([groupby] + ([split_by] if split_by is not None else []))
    if not len(a) or a.obs[keys].isna().any().any():
        raise ValueError("Cell annotations must be nonempty and complete")
    groups = ordered(a.obs[groupby])
    subsets = ordered(a.obs[split_by]) if split_by else [None]
    legends = [(groupby, colors_for(groups, style, palette))]
    if split_by:
        legends.append((split_by, colors_for(subsets, style, split_palette)))
    rng = np.random.default_rng(random_state)
    chunks = []
    for group in groups:
        ids = np.flatnonzero(a.obs[groupby].eq(group))
        if max_cells is not None and len(ids) > max_cells:
            ids = np.sort(rng.choice(ids, max_cells, replace=False))
        for sub in subsets:
            ix = ids if sub is None else ids[a.obs[split_by].iloc[ids].eq(sub).to_numpy(dtype=bool)]
            if len(ix):
                chunks.append((group, sub, ix))
    order = np.concatenate([c[2] for c in chunks])
    x = _expression(a, genes, layer, normalize)[order]
    raw = pd.DataFrame(
        (x.toarray() if sparse.issparse(x) else x).T, index=genes, columns=a.obs_names[order]
    )
    shown = raw.sub(raw.mean(axis=1), axis=0).div(raw.std(axis=1).fillna(1).replace(0, 1), axis=0)
    left = max(0.92, min(2.6, max(map(len, genes)) * 0.066 + 0.22))
    w = max(7.0, left + 1.95 + len(chunks) * 0.21)
    h = max(4.33, 2.22 + 0.16 * (len(groups) + len(subsets)))
    fig = plt.figure(figsize=(w, h))
    base = 0.14
    height = h - base - 0.62 - 0.20 * (len(keys) - 1)
    ax = fig.add_axes([left / w, base / h, (w - left - 1.84) / w, height / h])
    gap = 0.012 * len(order)
    cursor = 0
    pos = 0
    for i, (group, sub, ix) in enumerate(chunks):
        if i and (style == "scop" or chunks[i - 1][0] != group):
            cursor += gap
        end = cursor + len(ix)
        image = ax.imshow(
            shown.iloc[:, pos : pos + len(ix)],
            extent=(cursor, end, len(genes), 0),
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
            rasterized=True,
        )
        ax.add_patch(
            Rectangle(
                (cursor, 0), len(ix), len(genes), fill=False, ec="black", lw=0.65, clip_on=False
            )
        )
        for j, (_, mapping) in enumerate(legends):
            ax.add_patch(
                Rectangle(
                    (cursor, 1 + (0.045 + 0.19 * (len(keys) - j - 1)) / height),
                    len(ix),
                    0.19 / height,
                    transform=ax.get_xaxis_transform(),
                    fc=mapping[(group, sub)[j]],
                    ec="black",
                    lw=0.65,
                    clip_on=False,
                )
            )
        cursor = end
        pos += len(ix)
    ax.set(xlim=(0, cursor), ylim=(len(genes), 0), xticks=[])
    ticks = np.unique(np.rint(np.linspace(0, len(genes) - 1, min(20, len(genes)))).astype(int))
    ax.set_yticks(ticks + 0.5, [genes[i] for i in ticks], fontsize=8)
    ax.tick_params(axis="y", length=10, width=0.55)
    ax.set_title(groupby, pad=20 + 14 * (len(keys) - 1), fontsize=12)
    if split_by:
        ax.text(
            -0.01,
            1 + 0.14 / height,
            split_by,
            ha="right",
            va="center",
            transform=ax.transAxes,
            fontsize=9.5,
        )
    _guides(fig, image, legends, w - 1.765, limit, normalize, layer, h - 1.85)
    ax.cellscope_table = shown
    ax.cellscope_cells = raw.columns
    return finish_plot(ax, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def cell_cor_heatmap(
    data,
    *,
    groupby,
    features=None,
    layer=None,
    mod="gex",
    style="scop",
    palette=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Cosine similarity between group mean expression profiles on selected features."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    a = modality(data, mod)
    keys = ordered(a.obs[groupby])
    if len(keys) < 2:
        raise ValueError("At least two groups are required")
    x = _expression(a, names(features if features is not None else a.var_names), layer, False)
    means = np.vstack(
        [
            np.asarray(x[a.obs[groupby].eq(k).fillna(False).to_numpy(dtype=bool)].mean(0)).ravel()
            for k in keys
        ]
    )
    norms = np.linalg.norm(means, axis=1)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Each mean profile must be finite and nonzero")
    unit = means / norms[:, None]
    scores = np.clip(unit @ unit.T, -1, 1)
    colors = colors_for(keys, style, palette)
    h = max(4.33, 0.45 + len(keys) * 0.37)
    w = max(7, 2 + 0.47 * len(keys))
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0.085, 0.04, 0.702, 0.825])
    low = float(scores.min())
    image = ax.imshow(
        scores,
        cmap="RdBu_r",
        interpolation="nearest",
        aspect="auto",
        vmin=low if low < 1 else 0,
        vmax=1,
    )
    ax.set(xticks=[], yticks=[])
    ax.set_title("Ref:" + groupby, fontsize=12, pad=24)
    ax.set_ylabel("Query:" + groupby, fontsize=12, labelpad=24)
    for j, c in enumerate(colors.values()):
        ax.add_patch(
            Rectangle(
                (j - 0.5, 1.008),
                1,
                0.054,
                transform=ax.get_xaxis_transform(),
                clip_on=False,
                fc=c,
                ec="black",
                lw=0.55,
            )
        )
        ax.add_patch(
            Rectangle(
                (-0.045, j - 0.5),
                0.039,
                1,
                transform=ax.get_yaxis_transform(),
                clip_on=False,
                fc=c,
                ec="black",
                lw=0.55,
            )
        )
    bar = fig.add_axes([0.80, 0.515, 0.021, 0.185])
    cb = fig.colorbar(image, cax=bar, format="%g")
    cb.locator = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
    cb.update_ticks()
    bar.tick_params(labelsize=8, direction="in", length=2, pad=3)
    bar.set_title("Cosine similarity", loc="left", fontsize=9, fontweight="bold", pad=4)
    fig.text(0.8, 0.46, "Query:" + groupby, fontsize=9, weight="bold")
    for j, (key, c) in enumerate(colors.items()):
        y = 0.428 - j * 0.155 / h
        fig.add_artist(
            Rectangle(
                (0.80, y - 0.075 / h),
                0.15 / w,
                0.15 / h,
                transform=fig.transFigure,
                fc=c,
                ec="black",
                lw=0.6,
            )
        )
        fig.text(0.8 + 0.18 / w, y, str(key), va="center", fontsize=9)
    ax.cellscope_table = pd.DataFrame(scores, index=keys, columns=keys)
    return finish_plot(ax, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)
