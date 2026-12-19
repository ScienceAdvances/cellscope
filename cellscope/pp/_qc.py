from __future__ import annotations

from collections.abc import Mapping

import anndata
import numpy as np
import pandas as pd
from scipy import sparse

from .. import _logging as feedback
from .._core import _groups, counts, modality, record, sync_obs


def qc(
    data,
    *,
    mod="gex",
    layer=None,
    mito_pattern=r"(?i)^mt-",
    min_genes=0,
    min_counts=0,
    max_pct_mito=100.0,
    key_added="qc_pass",
    batch_key=None,
    min_cells=None,
    filter=False,
    gene_join="union",
):
    """QC defaults to X; optional batch-wise cell/gene filtering via filter=True.

    Legacy calls without batch_key/min_cells only annotate cells by default.
    Batch-wise QC also records gene support per library; gene_join controls the
    shared feature space. Always assign the return value when filtering.
    """
    if batch_key is not None or min_cells is not None or filter:

        return basic_qc(
            data, mod=mod, layer=layer, batch_key=batch_key, min_genes=min_genes,
            min_cells=0 if min_cells is None else min_cells, min_counts=min_counts,
            max_pct_mito=max_pct_mito, mito_pattern=mito_pattern, key_added=key_added,
            filter=filter, gene_join=gene_join,
        )
    import scanpy as sc

    adata = modality(data, mod)
    counts(adata, layer)
    if min_genes < 0 or min_counts < 0 or not 0 <= max_pct_mito <= 100:
        raise ValueError("QC thresholds must be nonnegative; mitochondrial percentage is 0..100")
    adata.var["mt"] = adata.var_names.str.contains(mito_pattern, regex=True)
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], layer=layer, percent_top=None, log1p=False, inplace=True
    )
    adata.obs[key_added] = (
        adata.obs["n_genes_by_counts"].ge(min_genes)
        & adata.obs["total_counts"].ge(min_counts)
        & adata.obs["pct_counts_mt"].le(max_pct_mito)
    )
    record(
        adata,
        key_added,
        {
            "layer": layer,
            "min_genes": min_genes,
            "min_counts": min_counts,
            "max_pct_mito": max_pct_mito,
        },
        backend="scanpy",
    )
    sync_obs(data, mod)
    return data


def filter_cells(data, *, key="qc_pass", mod="gex", copy=True):
    """Return a subset across all modalities, using a selected modality's mask."""
    adata = modality(data, mod)
    keep = adata.obs[key]
    if keep.isna().any() or not pd.api.types.is_bool_dtype(keep):
        raise ValueError("Filter key must contain nonmissing boolean values")
    result = data[adata.obs_names[keep]]
    return result.copy() if copy else result


def mad_outliers(data, *, metrics, mod="gex", batch_key=None, nmads=3, key_added="qc_outlier"):
    """Mark robust QC outliers within batches; do not filter observations."""
    from scipy.stats import median_abs_deviation

    adata = modality(data, mod)
    if nmads <= 0 or not metrics:
        raise ValueError("Supply metrics and positive nmads")
    flags = pd.Series(False, index=adata.obs_names)
    groups = (
        adata.obs.groupby(batch_key, observed=True).groups
        if batch_key
        else {"all": adata.obs_names}
    )
    for idx in groups.values():
        for metric in metrics:
            values = adata.obs.loc[idx, metric]
            threshold = nmads * median_abs_deviation(values.dropna())
            flags.loc[idx] |= values.isna() | np.abs(values - values.median()).gt(threshold)
    adata.obs[key_added] = flags
    sync_obs(data, mod)
    return data


def _value(value, batch):
    return value[batch] if isinstance(value, Mapping) else value


def basic_qc(
    data, *, mod="gex", layer=None, batch_key=None, min_genes=0, min_cells=0,
    min_counts=0, max_pct_mito=100, mito_pattern=r"(?i)^mt-", key_added="qc_pass",
    filter=False, gene_join="union",
):
    """Batch-wise minimum cell/gene QC, with explicitly union/intersection genes.

    min_genes is detected genes per cell; min_cells is cells detecting each gene
    within a library. Union retains genes passing in any remaining library and
    does not zero out observed counts in others. Iterate monotonically to a
    stable cell/feature subset. No-filter mode only annotates the proposed mask.
    """
    import scanpy as sc

    adata = modality(data, mod)
    matrix = sparse.csr_matrix(counts(adata, layer))
    groups = _groups(adata, batch_key)
    if gene_join not in {"union", "intersection"}:
        raise ValueError("gene_join must be union or intersection")
    if not 0 <= max_pct_mito <= 100:
        raise ValueError("max_pct_mito must be in [0,100]")
    for batch in groups:
        for value in (min_genes, min_cells, min_counts):
            v = _value(value, batch)
            if not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v) or v < 0:
                raise ValueError("Minimum thresholds must be finite and nonnegative")
    adata.var["mt"] = adata.var_names.str.contains(mito_pattern, regex=True)
    sc.pp.calculate_qc_metrics(adata, layer=layer, qc_vars=["mt"], percent_top=None, inplace=True)
    cells = adata.obs.pct_counts_mt.le(max_pct_mito).to_numpy()
    genes = np.ones(adata.n_vars, dtype=bool)
    iteration = 0
    while True:
        iteration += 1
        next_cells = cells.copy()
        detected = np.zeros((adata.n_vars, len(groups)), dtype=np.int64)
        pass_genes = np.zeros((adata.n_vars, len(groups)), dtype=bool)
        for j, (batch, positions) in enumerate(groups.items()):
            if iteration == 1:
                feedback.info(f"QC [{j + 1}/{len(groups)}] {batch} | {len(positions):,} cells")
            feedback.progress(f"QC iteration {iteration} | [{j + 1}/{len(groups)}] {batch} | checking cell/gene support")
            block = matrix[positions][:, genes]
            n_genes = np.asarray((block > 0).sum(axis=1)).ravel()
            n_counts = np.asarray(block.sum(axis=1)).ravel()
            next_cells[positions] &= (n_genes >= _value(min_genes, batch)) & (n_counts >= _value(min_counts, batch))
            selected = positions[next_cells[positions]]
            if len(selected):
                detected[:, j] = np.asarray((matrix[selected] > 0).sum(axis=0)).ravel()
                pass_genes[:, j] = detected[:, j] >= _value(min_cells, batch)
        active = np.array([next_cells[p].any() for p in groups.values()])
        next_genes = genes & (
            (pass_genes[:, active].any(axis=1) if gene_join == "union" else pass_genes[:, active].all(axis=1))
            if active.any() else False
        )
        if np.array_equal(cells, next_cells) and np.array_equal(genes, next_genes):
            break
        cells, genes = next_cells, next_genes
    adata.obs[key_added] = cells
    feedback.debug(f"QC | stable after {iteration} iterations | gene_join={gene_join}")
    for j, (batch, positions) in enumerate(groups.items()):
        feedback.info(f"QC {batch} | cells {len(positions):,} -> {int(cells[positions].sum()):,} | {int(pass_genes[:, j].sum()):,} genes supported")
    adata.var["qc_gene_pass"] = genes
    adata.varm["qc_gene_detected_cells_by_batch"] = detected
    adata.varm["qc_gene_pass_by_batch"] = pass_genes
    summary = pd.DataFrame([
        {"batch": b, "before_cells": len(p), "after_cells": int(cells[p].sum()),
         "genes_passing_in_batch": int(pass_genes[:, j].sum())}
        for j, (b, p) in enumerate(groups.items())
    ])
    record(adata, "basic_qc", {
        "batch_key": batch_key or "", "batch_order": list(groups), "layer": layer or "X",
        "min_genes": min_genes, "min_cells": min_cells, "min_counts": min_counts,
        "max_pct_mito": max_pct_mito, "gene_join": gene_join, "summary": summary,
    }, backend="scanpy")
    sync_obs(data, mod)
    if not filter:
        return data
    if not cells.any() or not genes.any():
        raise ValueError("QC removed all cells or genes; inspect masks and thresholds")
    result = data[adata.obs_names[cells]].copy()
    if hasattr(result, "mod"):
        result.mod[mod] = result.mod[mod][:, genes].copy()
        result.update()
    else:
        result = result[:, genes].copy()
    sc.pp.calculate_qc_metrics(modality(result, mod), layer=layer, qc_vars=["mt"], percent_top=None, inplace=True)
    return result


def filter_qc(
    data, *, batch_key=None, mod="gex", layer=None, method="mad", nmads=3,
    mad_metrics=("log1p_total_counts", "log1p_n_genes_by_counts"),
    min_counts=None, max_counts=None, min_genes=None, max_genes=None,
    max_pct_mito=20, mito_pattern=r"(?i)^mt-", zero_mad="skip",
    remove_mito_genes=False, filter=True,
):
    """One entry for mitochondrial-cell and per-library MAD/fixed QC filtering.

    MAD uses unscaled median absolute deviation, independently within batches;
    log1p UMI/gene metrics are two-tailed, pct_counts_mt is upper-tailed. With
    zero_mad='skip' constant/degenerate metrics do not impose a zero-width gate;
    'strict' flags deviations from the median. High-mito cells and mitochondrial
    genes are distinct: genes are retained unless remove_mito_genes=True.
    """
    import scanpy as sc
    from scipy.stats import median_abs_deviation

    adata = modality(data, mod)
    counts(adata, layer)
    groups = _groups(adata, batch_key)
    if method not in {"mad", "fixed", "both"} or zero_mad not in {"skip", "strict"}:
        raise ValueError("method must be mad/fixed/both; zero_mad must be skip/strict")
    if not np.isfinite(nmads) or nmads <= 0:
        raise ValueError("nmads must be positive")
    if method == "mad" and any(v is not None for v in (min_counts, max_counts, min_genes, max_genes)):
        raise ValueError("Use method='both' to combine fixed UMI/gene limits with MAD")
    adata.var["mt"] = adata.var_names.str.contains(mito_pattern, regex=True)
    sc.pp.calculate_qc_metrics(adata, layer=layer, qc_vars=["mt"], percent_top=None, inplace=True)
    flags = {key: np.zeros(adata.n_obs, dtype=bool) for key in ("mito", "mad", "fixed")}
    thresholds = []
    for batch, positions in groups.items():
        feedback.progress(f"QC filtering {batch} | method={method} | {len(positions):,} cells | max_pct_mito={_value(max_pct_mito, batch) if max_pct_mito is not None else 'disabled'}")
        if max_pct_mito is not None:
            upper = _value(max_pct_mito, batch)
            if not np.isfinite(upper) or not 0 <= upper <= 100:
                raise ValueError("max_pct_mito must be in [0,100]")
            values = adata.obs.iloc[positions].pct_counts_mt.to_numpy()
            flags["mito"][positions] = ~np.isfinite(values) | (values > upper)
        if method in {"fixed", "both"}:
            for metric, lower, upper in (
                ("total_counts", min_counts, max_counts),
                ("n_genes_by_counts", min_genes, max_genes),
            ):
                lo = -np.inf if lower is None else _value(lower, batch)
                hi = np.inf if upper is None else _value(upper, batch)
                if np.isnan(lo) or np.isnan(hi) or lo > hi:
                    raise ValueError("Invalid fixed QC limits")
                values = adata.obs.iloc[positions][metric].to_numpy()
                flags["fixed"][positions] |= (values < lo) | (values > hi) | ~np.isfinite(values)
                thresholds.append({"batch": batch, "metric": metric, "method": "fixed", "lower": lo, "upper": hi})
        if method in {"mad", "both"}:
            for metric in mad_metrics:
                values = adata.obs.iloc[positions][metric].to_numpy(dtype=float)
                finite = np.isfinite(values)
                center = np.median(values[finite]) if finite.any() else np.nan
                mad = median_abs_deviation(values[finite], scale=1) if finite.any() else np.nan
                skipped = bool(mad == 0 and zero_mad == "skip")
                lower = -np.inf if metric == "pct_counts_mt" or skipped else center - nmads * mad
                upper = np.inf if skipped else center + nmads * mad
                flags["mad"][positions] |= ~finite | (values < lower) | (values > upper)
                thresholds.append({"batch": batch, "metric": metric, "method": "mad", "median": center,
                                   "mad": mad, "lower": lower, "upper": upper, "zero_mad_skipped": skipped})
    for reason, mask in flags.items():
        adata.obs[f"qc_fail_{reason}"] = mask
    keep = ~(flags["mito"] | flags["mad"] | flags["fixed"])
    for batch, positions in groups.items():
        feedback.info(f"QC filtering {batch} | keep {int(keep[positions].sum()):,}/{len(positions):,} cells")
        feedback.debug(f"QC filtering {batch} | failed: mito={int(flags['mito'][positions].sum())}, MAD={int(flags['mad'][positions].sum())}, fixed={int(flags['fixed'][positions].sum())} (reasons may overlap)")
    adata.obs["filter_qc_pass"] = keep
    summary = pd.DataFrame([
        {"batch": b, "before_cells": len(p), "after_cells": int(keep[p].sum())}
        for b, p in groups.items()
    ])
    threshold_table = pd.DataFrame(thresholds)
    if "zero_mad_skipped" in threshold_table:
        threshold_table["zero_mad_skipped"] = threshold_table["zero_mad_skipped"].astype("boolean").fillna(False).astype(bool)
    adata.uns["filter_qc_thresholds"] = threshold_table
    columns = [
        "total_counts", "n_genes_by_counts", "pct_counts_mt",
        "qc_fail_mito", "qc_fail_mad", "qc_fail_fixed", "filter_qc_pass",
    ]
    if batch_key is not None:
        columns.insert(0, batch_key)
    adata.uns["filter_qc_all_cells"] = adata.obs[list(dict.fromkeys(columns))].copy()
    record(adata, "filter_qc", {
        "batch_key": batch_key or "", "layer": layer or "X", "method": method,
        "nmads": nmads, "mad_metrics": list(mad_metrics), "max_pct_mito": max_pct_mito,
        "zero_mad": zero_mad, "remove_mito_genes": remove_mito_genes, "summary": summary,
        "metrics_before_mito_gene_removal": True,
    }, backend="scanpy")
    sync_obs(data, mod)
    if filter and not keep.any():
        raise ValueError("QC removed all cells; inspect filter_qc_all_cells and thresholds")
    result = data[adata.obs_names[keep]].copy() if filter else data
    if remove_mito_genes:
        feedback.info(f"QC | removing {int(modality(result, mod).var['mt'].sum()):,} mitochondrial genes; metrics retain pre-removal meaning")
        if modality(result, mod).var["mt"].all():
            raise ValueError("Removing mitochondrial genes would leave no genes")
        if hasattr(result, "mod"):
            result.mod[mod] = result.mod[mod][:, ~result.mod[mod].var["mt"]].copy()
            result.update()
        else:
            result = result[:, ~result.var["mt"]].copy()
    return result


def subset(adata: anndata.AnnData, subsets: dict, inplace: bool = False) -> anndata.AnnData | None:
    """
    filter/subset a AnnData according to subsets conditions
    """
    import numpy as np

    keep = np.ones(adata.n_obs, dtype=bool)
    for key, condition in subsets.items():
        series = adata.obs[key]
        if callable(condition):
            mask = condition(series)
        elif isinstance(condition, (list, tuple, set)):
            mask = series.isin(condition)
        elif isinstance(condition, str) and "x" in condition:
            # Preserve trusted, vectorized legacy predicates such as 'x > 3'.
            mask = series.to_frame("x").eval(condition)
        else:
            mask = series.eq(condition)
        keep &= np.asarray(mask, dtype=bool)
    if inplace:
        adata._inplace_subset_obs(keep)
        return None
    return adata[keep].copy()
