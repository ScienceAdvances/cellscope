"""Plots return native axes and never save files implicitly."""

import numpy as np

from .._core import modality
from ._axes import embedding_axes, validate_axes
from ._output import finish_plot, reject_save
from ._style import palette as color_map
from ._style import scanpy_defaults


def embedding(
    data,
    *,
    mod="gex",
    basis="umap",
    color=None,
    frameon=None,
    axis_length=None,
    axis_origin=None,
    dim1label=None,
    dim2label=None,
    labels=None,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
    **kwargs,
):
    """Plot an embedding with full axes (True) or corner arrows (False).

    Set frameon explicitly to override Scanpy defaults. The corner origin and
    length are panel fractions. Set palette independently of the axes.
    Labels, cutoff or quantiles select the annotated single-field cell_dim
    layout. The legacy style keyword also selects that layout.
    """
    reject_save(kwargs)
    style = kwargs.pop("style", None)
    return_fig = kwargs.pop("return_fig", False)
    if style is not None or labels is not None or "cutoff" in kwargs or "quantiles" in kwargs:
        from ._reference import cell_dim

        if not isinstance(color, str):
            raise ValueError("Select one color column or feature for annotated embeddings")
        if axis_origin is not None:
            kwargs["axis_origin"] = axis_origin
        if axis_length is not None:
            kwargs["axis_length"] = axis_length
        panel = cell_dim(
            data,
            color=color,
            basis=basis,
            mod=mod,
            frameon=True if frameon is None else frameon,
            dim1label=dim1label,
            dim2label=dim2label,
            labels=labels,
            style=style,
            ax=ax,
            filename=filename,
            outdir=outdir,
            formats=formats,
            dpi=dpi,
            show=show,
            **kwargs,
        )
        return panel.figure if return_fig else panel
    import scanpy as sc

    axis_origin = (0.06, 0.06) if axis_origin is None else axis_origin
    axis_length = 0.12 if axis_length is None else axis_length
    validate_axes(axis_origin, axis_length)
    adata = modality(data, mod)
    scanpy_defaults(adata, color, kwargs)
    result = sc.pl.embedding(
        adata, basis=basis, color=color, ax=ax, frameon=frameon, show=False, save=False, **kwargs
    )
    axes = result if isinstance(result, list) else [result]
    for panel in axes:
        if frameon is not None or dim1label is not None or dim2label is not None:
            embedding_axes(
                panel,
                panel.axison if frameon is None else frameon,
                axis_origin,
                axis_length,
                dim1label,
                dim2label,
            )
    return finish_plot(
        axes[0].figure if return_fig else result,
        filename=filename,
        outdir=outdir,
        formats=formats,
        dpi=dpi,
        show=show,
    )


def dotplot(data, var_names, *, groupby, mod="gex", filename=None, outdir=".", formats=("pdf", "png"), dpi=300, show=False, **kwargs):
    import scanpy as sc

    reject_save(kwargs)
    kwargs["show"] = False
    kwargs["save"] = False
    kwargs.setdefault("use_raw", False)
    kwargs.setdefault("return_fig", True)
    if "color_map" not in kwargs:
        kwargs.setdefault("cmap", "YlOrRd")
    result = sc.pl.dotplot(modality(data, mod), var_names, groupby=groupby, **kwargs)
    return finish_plot(result, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def heatmap(data, var_names, *, groupby, mod="gex", filename=None, outdir=".", formats=("pdf", "png"), dpi=300, show=False, **kwargs):
    import scanpy as sc

    reject_save(kwargs)
    kwargs["show"] = False
    kwargs["save"] = False
    kwargs.setdefault("use_raw", False)
    result = sc.pl.heatmap(modality(data, mod), var_names, groupby=groupby, **kwargs)
    return finish_plot(result, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def qc(
    data,
    *,
    keys=("total_counts", "n_genes_by_counts", "pct_counts_mt"),
    mod="gex",
    groupby=None,
    ax=None, figsize=None, xlabel=None, ylabel=None, title=None, ylim=None,
    filename=None, outdir=".", formats=("pdf", "png"), dpi=300, show=False,
    **kwargs,
):
    import scanpy as sc

    reject_save(kwargs)
    kwargs["show"] = False
    kwargs["save"] = False
    import matplotlib.pyplot as plt

    with plt.rc_context({"figure.figsize": figsize} if figsize is not None else {}):
        result = sc.pl.violin(modality(data, mod), list(keys), groupby=groupby, ax=ax, **kwargs)
    panel_source = result.axes if not hasattr(result, "set") and hasattr(result, "axes") else result
    panels = np.atleast_1d(panel_source).ravel()
    for panel in panels:
        if hasattr(panel, "set"):
            options = {k: v for k, v in {"xlabel": xlabel, "ylabel": ylabel, "title": title, "ylim": ylim}.items() if v is not None}
            panel.set(**options)
    return finish_plot(result, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def cell_composition(table, *, value="fraction", palette=None, order=None, ax=None, filename=None, outdir=".", formats=("pdf", "png"), dpi=300, show=False, **kwargs):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    reject_save(kwargs)
    matrix = table.pivot(index="sample_id", columns="group", values=value).fillna(0)
    if order is not None:
        if len(order) != len(matrix) or set(order) != set(matrix.index):
            raise ValueError("order must include each sample exactly once")
        matrix = matrix.loc[order]
    if not {"color", "cmap", "colormap"}.intersection(kwargs):
        kwargs["color"] = color_map(matrix.columns, palette)
    ax.cellscope_table = matrix
    matrix.plot.bar(stacked=True, ax=ax, **kwargs)
    ax.set_ylabel(value)
    return finish_plot(ax, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)
