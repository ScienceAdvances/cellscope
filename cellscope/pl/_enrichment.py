"""Enrichment and activity plots delegated to mRNA's themed Matplotlib layer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._core import dependency, modality
from ._output import finish_plot


def _mr_plot():
    return dependency("mRNA", "enrichment")


def _result(source, key, *, profiles=False):
    if isinstance(source, pd.DataFrame):
        return source.copy(), None
    entry = getattr(source, "uns", {}).get("cellscope", {}).get(key)
    if not isinstance(entry, dict) or "table" not in entry:
        raise KeyError(f"cellscope result {key!r} with a stored table was not found")
    table = entry["table"].copy()
    table.attrs["mRNA"] = dict(entry.get("params", {}) or {})
    return table, entry.get("profiles") if profiles else None


def _container(table, *, key="gsea", profiles=None):
    from anndata import AnnData

    entry = {"table": table}
    if profiles is not None:
        entry["profiles"] = profiles
    return AnnData(
        np.zeros((1, 1)),
        obs=pd.DataFrame(index=["_"]),
        var=pd.DataFrame(index=["_"]),
        uns={"mRNA": {key: entry}},
    )


def enrichment(
    source,
    *,
    key="ora",
    top_n=15,
    kind="dot",
    wrap_width=35,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Enrichplot-style dot or bar plot for a cellscope ORA table."""
    table, _ = _result(source, key)
    axis = _mr_plot().pl.enrichment(table, top_n=top_n, kind=kind, wrap_width=wrap_width, ax=ax)
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def gsea_dotplot(
    source,
    *,
    key="gsea",
    top_n=15,
    wrap_width=35,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Plot top GSEA terms with NES on x, FDR driving colour and size."""
    table, _ = _result(source, key)
    container = _container(table, key=key)
    axis = _mr_plot().pl.gsea_dotplot(container, key=key, top_n=top_n, wrap_width=wrap_width, ax=ax)
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def gsea(
    source,
    *,
    term,
    key="gsea",
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Plot the running enrichment score for one GSEA term."""
    table, profiles = _result(source, key, profiles=True)
    if not isinstance(profiles, dict):
        raise KeyError(f"cellscope result {key!r} has no stored GSEA profiles")
    container = _container(table, key=key, profiles=profiles)
    axis = _mr_plot().pl.gsea(container, term=term, key=key, ax=ax)
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def gsea_ridge(
    source,
    *,
    key="gsea",
    terms=None,
    top_n=12,
    wrap_width=35,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Ridge densities of running enrichment scores for top GSEA terms."""
    table, profiles = _result(source, key, profiles=True)
    if not isinstance(profiles, dict):
        raise KeyError(f"cellscope result {key!r} has no stored GSEA profiles")
    container = _container(table, key=key, profiles=profiles)
    axis = _mr_plot().pl.gsea_ridge(
        container,
        key=key,
        terms=terms,
        top_n=top_n,
        wrap_width=wrap_width,
        ax=ax,
    )
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)


def activity_heatmap(
    data,
    *,
    key,
    groupby=None,
    order=None,
    standardize=True,
    annotate=None,
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
    mod="gex",
):
    """Heat map of activity or gene-set scores stored in ``obsm[key]``."""
    adata = modality(data, mod)
    axis = _mr_plot().pl.activity_heatmap(
        adata,
        key=key,
        groupby=groupby,
        order=order,
        standardize=standardize,
        annotate=annotate,
        ax=ax,
    )
    return finish_plot(axis, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)
