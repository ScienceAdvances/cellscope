"""Plots return native axes and never save files implicitly."""

import numpy as np

from .._core import modality
from ._output import finish_plot, reject_save
from ._style import palette as color_map
from ._style import scanpy_defaults


def embedding(
    data,
    *,
    mod="gex",
    basis="umap",
    color=None,
    style=None,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
    **kwargs,
):
    if style is not None:
        from ._reference import cell_dim

        if not isinstance(color, str):
            raise ValueError("Select one color column or feature for reference embeddings")
        return cell_dim(
            data,
            color=color,
            basis=basis,
            mod=mod,
            style=style,
            ax=ax,
            filename=filename,
            outdir=outdir,
            formats=formats,
            dpi=dpi,
            show=show,
            **kwargs,
        )
    import scanpy as sc

    reject_save(kwargs)
    kwargs["show"] = False
    kwargs["save"] = False
    adata = modality(data, mod)
    scanpy_defaults(adata, color, kwargs)
    result = sc.pl.embedding(adata, basis=basis, color=color, ax=ax, **kwargs)
    return finish_plot(
        result, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show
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
