"""Inspection-only QC summary from the saved pre-filter population."""

import numpy as np
import pandas as pd

from .._core import modality
from ._output import finish_plot
from ._style import clean, panels


def qc_report(
    data,
    *,
    batch_key=None,
    mod="gex",
    ax=None,
    filename=None,
    outdir=".",
    formats=("pdf", "png"),
    dpi=300,
    show=False,
):
    """Show yield, QC metrics and exact overlapping failure combinations."""
    adata = modality(data, mod)
    saved = adata.uns.get("filter_qc_all_cells")
    obs = adata.obs.copy() if saved is None else saved.copy()
    params = adata.uns.get("cellscope", {}).get("filter_qc", {}).get("params", {})
    batch_key = batch_key or params.get("batch_key") or None
    key = "filter_qc_pass" if "filter_qc_pass" in obs else "qc_pass"
    if key not in obs or obs[key].isna().any():
        raise ValueError("Run pp.qc or pp.filter_qc before requesting a report")
    if batch_key and batch_key not in obs:
        raise ValueError(
            "Batch labels must exist on the pre-filter table. Pass batch_key to filter_qc."
        )
    obs["_batch"] = obs[batch_key] if batch_key else "All"
    if obs._batch.isna().any():
        raise ValueError("Missing batch labels")
    summary = obs.groupby("_batch", observed=True)[key].agg(total="size", kept="sum")
    summary["removed"] = summary.total - summary.kept
    summary["retained_pct"] = 100 * summary.kept / summary.total
    flags = [c for c in obs if c.startswith("qc_fail_")]
    failed = obs.loc[~obs[key]]
    if flags and len(failed):
        totals = failed[flags].value_counts()
        labels = [k.removeprefix("qc_fail_") for k in flags]
        totals.index = [
            " + ".join(k for k, on in zip(labels, mask) if on) or "Unspecified"
            for mask in totals.index
        ]
    else:
        totals = pd.Series({"Unspecified": len(failed)}) if len(failed) else pd.Series(dtype=int)
    axes = panels(4, 2, size=(5, 3.5), ax=ax)
    a, b, c, d = axes
    x = np.arange(len(summary))
    a.bar(x, summary.kept, color="#287D88", label="Kept")
    a.bar(x, summary.removed, bottom=summary.kept, color="#E78B70", label="Excluded")
    a.set_xticks(x, summary.index, rotation=30, ha="right")
    a.legend(frameon=False, fontsize=8)
    a.cellscope_table = summary
    a.cellscope_thresholds = adata.uns.get("filter_qc_thresholds", pd.DataFrame()).copy()
    clean(a, "Pre-filter cells" if saved is not None else "Cells available for QC")
    for passed, col in [(False, "#D96C50"), (True, "#287D88")]:
        part = obs.loc[obs[key].eq(passed)]
        b.scatter(
            part.total_counts, part.n_genes_by_counts, s=5, color=col, alpha=0.55, rasterized=True
        )
    b.set(xlabel="UMI counts", ylabel="Detected genes")
    clean(b, "Library complexity")
    c.barh(range(len(totals)), totals, color="#CC5949")
    c.set_yticks(range(len(totals)), totals.index)
    c.cellscope_table = totals
    c.set_xlabel("Excluded cells")
    if not len(totals):
        c.text(0.5, 0.5, "No exclusions", ha="center", transform=c.transAxes)
    clean(c, "Exact failure combinations")
    for i, (_, sub) in enumerate(obs.groupby("_batch", observed=True)):
        d.boxplot(
            sub.pct_counts_mt.dropna(),
            positions=[i],
            widths=0.5,
            patch_artist=True,
            boxprops={"facecolor": "#A2CED3"},
            medianprops={"color": "#213143"},
            flierprops={"markersize": 2},
        )
    threshold = params.get("max_pct_mito")
    if threshold is not None and np.isscalar(threshold):
        d.axhline(float(threshold), ls="--", lw=1, color="#CC5949")
    d.set_xticks(x, summary.index, rotation=30, ha="right")
    d.set_ylabel("Mitochondrial counts (%)")
    clean(d, "Mitochondrial fraction")
    return finish_plot(axes, filename=filename, outdir=outdir, formats=formats, dpi=dpi, show=show)
