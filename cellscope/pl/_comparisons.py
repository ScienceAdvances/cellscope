"""Display observed samples and existing contrasts without re-fitting models."""

import numpy as np

from ..tl._summaries import select_result
from ._output import finish_plot, reject_save
from ._style import DIVERGING, MUTED, clean, label_points, panels
from ._style import palette as color_map


def sample_plot(
    table,
    *,
    condition_col,
    donor_col=None,
    value="fraction",
    group=None,
    gene=None,
    order=None,
    palette=None,
    ncols=3,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Plot one observation per sample with optional matching by donor.

    Input is a cell_composition or sample_expression table. Only donors observed
    at both adjacent levels are connected. Missing measurements are never zeros.
    """
    data = table.copy()
    for key, selected in (("group", group), ("gene", gene)):
        if selected is not None:
            data = data.loc[data[key].eq(selected)]
    if data.empty:
        raise ValueError("No samples selected")
    keys = ["group"] + (["gene"] if "gene" in data else [])
    ids = ["sample_id", condition_col] + ([donor_col] if donor_col else [])
    if data[ids + keys].isna().any().any() or data.duplicated(keys + ["sample_id"]).any():
        raise ValueError("Expected unique samples per panel and complete identifiers")
    if data[ids].drop_duplicates().sample_id.duplicated().any():
        raise ValueError("Inconsistent donor or condition for a sample")
    if donor_col and data.duplicated([*keys, donor_col, condition_col]).any():
        raise ValueError("Expected one sample per donor and condition in each panel")
    conditions = list(order) if order is not None else list(data[condition_col].unique())
    if len(set(conditions)) != len(conditions) or set(conditions) != set(data[condition_col]):
        raise ValueError("order must contain every observed condition exactly once")
    colors = color_map(conditions, palette)
    groups = list(data.groupby(keys[0] if len(keys) == 1 else keys, observed=True, sort=False))
    axes = panels(len(groups), ncols, ax=ax)
    for axis, (label, block) in zip(axes, groups):
        block = block.reset_index(drop=True)
        block["displayed"] = np.isfinite(block[value])
        valid = block.loc[block.displayed].copy()
        valid["x"] = (
            valid[condition_col].astype(object).map(dict(zip(conditions, range(len(conditions)))))
        )
        jitter = np.random.default_rng(0).uniform(-0.075, 0.075, len(valid))
        valid["position"] = valid.x + jitter
        axis.cellscope_table = block.assign(position=valid.position)
        title = " · ".join(map(str, label)) if isinstance(label, tuple) else str(label)
        if donor_col:
            complete = 0
            for _, sub in valid.groupby(donor_col, observed=True):
                sub = sub.sort_values("x")
                complete += int(len(sub) == len(conditions))
                for _, run in sub.groupby(sub.x.diff().ne(1).cumsum()):
                    if len(run) > 1:
                        axis.plot(run.position, run[value], lw=1, color="#AAB7C4", zorder=1)
            title += f"  ({complete} complete)"
        labels = []
        for i, c in enumerate(conditions):
            sub = valid.loc[valid.x.eq(i)]
            labels.append(f"{c}\nn={len(sub)}")
            if len(sub):
                axis.scatter(
                    sub.position,
                    sub[value],
                    s=34,
                    color=colors[c],
                    edgecolor="white",
                    linewidth=0.6,
                    zorder=3,
                )
                axis.hlines(
                    sub[value].median(), i - 0.19, i + 0.19, color="#263948", lw=1.7, zorder=4
                )
        axis.set_xticks(range(len(labels)), labels)
        axis.set(
            xlim=(-0.5, len(labels) - 0.5),
            ylabel={
                "fraction": "Fraction",
                "cpm": "Pseudobulk CPM",
                "detection_pct": "Detected (%)",
            }.get(value, value),
        )
        clean(axis, title)
    return finish_plot(
        axes[0] if len(axes) == 1 else axes,
        filename=filename,
        outdir=outdir,
        formats=formats,
        dpi=dpi,
        show=show,
    )


def volcano(
    results,
    *,
    effect="log2FoldChange",
    pvalue="padj",
    group=None,
    comparison=None,
    reference=None,
    alpha=0.05,
    min_effect=1,
    label=None,
    top_n=0,
    gene="gene",
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
    **kwargs,
):
    """Show one contrast with signed hits. Missing tests are retained only in the table."""
    reject_save(kwargs)
    table = select_result(results, group=group, comparison=comparison, reference=reference)
    x, p = table[effect].astype(float), table[pvalue].astype(float)
    if (
        not 0 < alpha <= 1
        or not np.isfinite(min_effect)
        or min_effect < 0
        or top_n < 0
        or not p.dropna().between(0, 1).all()
    ):
        raise ValueError("Invalid threshold, probability, or top_n")
    valid = np.isfinite(x) & p.notna()
    if not valid.any():
        raise ValueError("No finite effect and probability pairs")
    floor = min(p[p.gt(0)].min(), alpha) if p.gt(0).any() else alpha
    y = -np.log10(p.clip(lower=max(floor / 10, np.nextafter(0.0, 1.0))))
    hit = valid & p.le(alpha) & x.abs().ge(min_effect) & x.ne(0)
    table["direction"] = np.select(
        [~valid, hit & x.gt(0), hit & x.lt(0)], ["untested", "up", "down"], default="other"
    )
    table["display_y"] = y.where(valid)
    axis = panels(1, ax=ax, size=(5, 4))[0]
    for cutoff in {-min_effect, min_effect}:
        axis.axvline(cutoff, color="#BEC8D1", lw=0.85, ls="--", zorder=0)
    axis.axhline(-np.log10(alpha), color="#BEC8D1", lw=0.85, ls="--", zorder=0)
    if "c" not in kwargs and "color" not in kwargs:
        kwargs["c"] = table.direction.map(
            {"up": "#CC5949", "down": "#386EB0", "other": MUTED}
        ).to_numpy()
    for key in ("s", "c", "color", "alpha"):
        if (
            key in kwargs
            and kwargs[key] is not None
            and not np.isscalar(kwargs[key])
            and len(kwargs[key]) == len(table)
        ):
            if key in {"c", "color"}:
                from matplotlib.colors import is_color_like

                if is_color_like(kwargs[key]):
                    continue
            kwargs[key] = np.asarray(kwargs[key])[valid]
    kwargs.setdefault("s", 14)
    kwargs.setdefault("linewidths", 0)
    kwargs.setdefault("rasterized", len(table) > 5000)
    axis.scatter(x[valid], y[valid], **kwargs)
    info = [str(table[k].iloc[0]) for k in ["group", "unit"] if k in table]
    if {"comparison", "reference"} <= set(table):
        info.append(f"{table.comparison.iloc[0]} vs {table.reference.iloc[0]}")
    axis.set(xlabel=effect, ylabel=f"−log10({pvalue})")
    axis.margins(y=0.16)
    axis.set_ylim(bottom=-0.025 * axis.get_ylim()[1])
    clean(axis, " · ".join(info) or None)
    if label is not None or top_n:
        chosen = [label] if isinstance(label, str) else [] if label is None else list(label)
        marks = valid & table[gene].isin(chosen)
        marks |= hit & (p.where(hit).rank(method="first") <= top_n)
        label_points(axis, zip(x[marks], y[marks], table.loc[marks, gene]))
    axis.cellscope_table = table
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def effect_heatmap(
    results,
    *,
    feature="gene",
    groupby="group",
    effect="log2FoldChange",
    pvalue="padj",
    comparison=None,
    reference=None,
    alpha=0.05,
    top_n=30,
    cmap=DIVERGING,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Compare signed effects (or NES) within one contrast. Dots mark adjusted hits."""
    table = select_result(results, comparison=comparison, reference=reference, multi=True)
    if table.duplicated([feature, groupby]).any():
        raise ValueError("Duplicate feature and group pairs")
    if not 0 < alpha <= 1 or not table[pvalue].dropna().between(0, 1).all():
        raise ValueError("Expected probabilities in [0, 1] and positive alpha")
    ordered = (
        table.groupby(feature, observed=True)[pvalue].min().sort_values().head(top_n).index
        if top_n is not None
        else table[feature].unique()
    )
    p = table.pivot(index=feature, columns=groupby, values=pvalue).loc[ordered]
    values = (
        table.pivot(index=feature, columns=groupby, values=effect).loc[ordered].where(p.notna())
    )
    values = values.where(np.isfinite(values))
    if not np.isfinite(values).any().any():
        raise ValueError("No tested effects")
    axis = matrix_plot(values, ax, cmap, effect, center=True)
    i, j = np.where((p.le(alpha) & values.notna()).to_numpy())
    axis.scatter(j, i, color="#182532", s=12, edgecolors="white", linewidths=0.55)
    axis.set_title(f"•  {pvalue} ≤ {alpha:g}     Grey: untested", fontsize=10, pad=10)
    axis.cellscope_pvalues = p
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def matrix_plot(values, ax, cmap, label, *, center=False):
    from matplotlib import colormaps

    if values.empty:
        raise ValueError("Cannot display an empty matrix")
    h, w = values.shape
    axis = panels(1, size=(min(18, max(4, 0.44 * w + 2)), min(18, max(3, 0.28 * h + 1.5))), ax=ax)[
        0
    ]
    bound = np.nanmax(np.abs(values.to_numpy(dtype=float))) or 1 if center else None
    options = {"vmin": -bound, "vmax": bound} if center else {}
    image = axis.imshow(
        values.to_numpy(dtype=float),
        cmap=colormaps.get_cmap(cmap).with_extremes(bad="#D5D9DE"),
        aspect="auto",
        interpolation="nearest",
        **options,
    )
    axis.set_xticks(range(w), values.columns, rotation=50, ha="right", fontsize=8)
    axis.set_yticks(range(h), values.index, fontsize=8)
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)
    axis.figure.colorbar(image, ax=axis, shrink=0.7, label=label, pad=0.03)
    axis.cellscope_table = values
    return axis


def ma_plot(
    results,
    *,
    abundance="baseMean",
    effect="log2FoldChange",
    pvalue="padj",
    group=None,
    comparison=None,
    reference=None,
    alpha=0.05,
    log_x=True,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Show signed effects against mean abundance from a single existing DE table."""
    table = select_result(results, group=group, comparison=comparison, reference=reference)
    x, y, p = (table[k].astype(float) for k in (abundance, effect, pvalue))
    if not 0 < alpha <= 1 or not p.dropna().between(0, 1).all():
        raise ValueError("Expected probabilities in [0, 1] and positive alpha")
    valid = np.isfinite(x) & np.isfinite(y) & p.notna()
    if log_x:
        valid &= x.gt(0)
    if not valid.any():
        raise ValueError("No tested features with valid abundance")
    axis = panels(1, ax=ax, size=(5, 4))[0]
    if log_x:
        from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter

        axis.set_xscale("log")
        axis.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=8))
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.xaxis.set_minor_formatter(NullFormatter())
    axis.axhline(0, color="#BAC4CE", lw=0.9)
    colors = np.select(
        [p.le(alpha) & y.gt(0), p.le(alpha) & y.lt(0)], ["#CC5949", "#386EB0"], default=MUTED
    )
    axis.scatter(
        x[valid], y[valid], c=colors[valid], s=12, linewidths=0, rasterized=len(table) > 5000
    )
    axis.set(xlabel=abundance, ylabel=effect)
    clean(axis, f"{group or 'MA'}  ·  {pvalue} ≤ {alpha:g}")
    axis.cellscope_table = table.assign(displayed=valid)
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def composition_effects(
    results,
    *,
    comparison,
    reference,
    alpha=0.05,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Plot the existing composition_test estimates and FDR, in percentage points."""
    table = results.sort_values("mean_difference").copy()
    if table.empty or table.group.duplicated().any() or not 0 < alpha <= 1:
        raise ValueError("Expected one estimate per group and a positive alpha <= 1")
    if not table.fdr.between(0, 1).all() or not table.mean_difference.between(-1, 1).all():
        raise ValueError("Expected finite fraction differences and FDR values")
    for field, value in [("comparison", comparison), ("reference", reference)]:
        if field in table.attrs and table.attrs[field] != value:
            raise ValueError(f"Supplied {field} does not match composition_test")
    y = np.arange(len(table))
    x = 100 * table.mean_difference
    colors = np.where(x >= 0, "#CC5949", "#386EB0")
    axis = panels(1, ax=ax, size=(5, max(2.6, 0.4 * len(table) + 1)))[0]
    axis.axvline(0, lw=0.9, color="#BEC8D1")
    axis.hlines(y, 0, x, color=colors, lw=1.6)
    axis.scatter(
        x,
        y,
        s=55,
        edgecolor=colors,
        facecolor=np.where(table.fdr.le(alpha), colors, "white"),
        zorder=3,
    )
    axis.set_yticks(y, [f"{k}   {p:.3g}" for k, p in zip(table.group, table.fdr)])
    axis.set(xlabel=f"{comparison} − {reference} (percentage points)", ylabel="Group   FDR")
    clean(axis, f"Filled points: FDR ≤ {alpha:g}")
    axis.cellscope_table = table
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)
