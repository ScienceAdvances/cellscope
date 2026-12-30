"""Tabular summaries for reproducible, sample-aware visual comparisons."""

import numpy as np
import pandas as pd
from scipy import sparse

from .._core import counts, modality
from ._detection import _group_keys


def names(features):
    values = [features] if isinstance(features, str) else list(features)
    if not values or len(set(values)) != len(values):
        raise ValueError("Expected one or more unique features")
    return values


def feature_values(adata, feature, layer=None):
    """Read a single column without materializing the entire expression matrix."""
    if feature in adata.var_names:
        matrix = adata.X if layer is None else adata.layers[layer]
        col = matrix[:, [adata.var_names.get_loc(feature)]]
        values = col.toarray() if sparse.issparse(col) else col
    elif feature in adata.obs:
        values = adata.obs[feature]
    else:
        raise KeyError(f"Unknown feature: {feature}")
    return np.asarray(values, dtype=float).ravel()


def sample_expression(
    data,
    genes,
    *,
    sample_col="sample_id",
    groupby="cell_type",
    condition_col=None,
    donor_col=None,
    min_cells=1,
    layer="counts",
    mod="gex",
):
    """Summarize raw counts for each sample, group and gene, including absent groups.

    The CPM denominator includes all genes in that sample and group. Below-threshold
    groups retain counts and an exclusion reason, with missing CPM and detection.
    """
    adata = modality(data, mod)
    genes = names(genes)
    _group_keys(adata, groupby, sample_col)
    if not isinstance(min_cells, (int, np.integer)) or min_cells < 1:
        raise ValueError("min_cells must be a positive integer")
    matrix = counts(adata, layer)
    idx = adata.var_names.get_indexer(genes)
    if (idx < 0).any():
        raise KeyError(f"Unknown genes: {np.asarray(genes)[idx < 0].tolist()}")
    obs = adata.obs
    metadata = [c for c in (condition_col, donor_col) if c is not None]
    reserved = {
        "sample_id",
        "group",
        "gene",
        "n_cells",
        "n_positive",
        "gene_counts",
        "total_counts",
        "detection_pct",
        "cpm",
        "status",
    }
    if (
        sample_col in metadata
        or len(set(metadata)) != len(metadata)
        or reserved.intersection(metadata)
    ):
        raise ValueError("Use distinct metadata columns that do not shadow output fields")
    samples = obs[[sample_col, *metadata]].drop_duplicates()
    if samples.isna().any().any() or samples[sample_col].duplicated().any():
        raise ValueError("Condition and donor must be nonmissing and constant within sample")
    pairs = pd.MultiIndex.from_product(
        [samples[sample_col], obs[groupby].unique()], names=["sample_id", "group"]
    )
    codes = pairs.get_indexer(pd.MultiIndex.from_frame(obs[[sample_col, groupby]]))
    membership = sparse.csr_matrix(
        (np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(pairs), len(codes))
    )
    base = pairs.to_frame(index=False)
    for col in metadata:
        base[col] = base.sample_id.map(samples.set_index(sample_col)[col])
    base["n_cells"] = np.bincount(codes, minlength=len(pairs))
    base["total_counts"] = membership @ np.asarray(matrix.sum(axis=1, dtype=float)).ravel()
    base["status"] = np.select(
        [base.n_cells.eq(0), base.n_cells.lt(min_cells), base.total_counts.eq(0)],
        ["absent", "low_cells", "zero_depth"],
        default="ok",
    )
    selected = matrix[:, idx]

    def aggregate(values):
        a = membership @ values
        return (a.toarray() if sparse.issparse(a) else np.asarray(a)).ravel()

    result = base.loc[base.index.repeat(len(genes))].reset_index(drop=True)
    result["gene"] = np.tile(genes, len(base))
    result["gene_counts"] = aggregate(selected)
    result["n_positive"] = aggregate(selected > 0).astype(int)
    valid = result.status.eq("ok")
    result["detection_pct"] = 100 * result.n_positive / result.n_cells.where(valid)
    result["cpm"] = 1e6 * result.gene_counts / result.total_counts.where(valid)
    result.attrs.update(layer=layer, min_cells=min_cells, groupby=groupby, sample_col=sample_col)
    return result


def select_result(table, *, group=None, comparison=None, reference=None, multi=False):
    result = table.copy()
    for key, value in (("group", group), ("comparison", comparison), ("reference", reference)):
        if value is not None:
            result = result.loc[result[key].eq(value)]
    if result.empty:
        raise ValueError("No rows match the requested comparison")
    for key in ("group", "comparison", "reference", "method", "unit"):
        if key == "group" and multi:
            continue
        if key in result and result[key].nunique(dropna=False) > 1:
            raise ValueError(f"Select one {key} before plotting or summarizing")
    return result


def de_summary(
    results,
    *,
    comparison=None,
    reference=None,
    alpha=0.05,
    min_effect=0,
    effect="log2FoldChange",
    pvalue="padj",
    feature="gene",
    groupby="group",
):
    """Classify observed within-group effects. No new testing or pooled adjustment."""
    if not 0 < alpha <= 1 or not np.isfinite(min_effect) or min_effect < 0:
        raise ValueError("Invalid alpha or min_effect")
    table = select_result(results, comparison=comparison, reference=reference, multi=True)
    if table.duplicated([feature, groupby]).any() or table[[feature, groupby]].isna().any().any():
        raise ValueError("Expected one row per unique feature and group")
    p, x = table[pvalue], table[effect]
    if not p.dropna().between(0, 1).all():
        raise ValueError("Probabilities must lie in [0, 1]")
    valid = np.isfinite(x) & np.isfinite(p)
    hits = valid & p.le(alpha) & x.abs().ge(min_effect) & x.ne(0)
    stats = (
        pd.DataFrame(
            {feature: table[feature], "tested": valid, "up": hits & x.gt(0), "down": hits & x.lt(0)}
        )
        .groupby(feature, observed=True)
        .sum()
    )
    count = stats.up + stats.down
    stats["pattern"] = np.select(
        [stats.tested.eq(0), count.eq(0), stats.up.gt(0) & stats.down.gt(0), count.eq(1)],
        ["untested", "no_hit", "opposite", "one_group"],
        default="shared_direction",
    )
    stats["n_groups"] = table[groupby].nunique()
    stats.attrs.update(alpha=alpha, min_effect=min_effect)
    return stats.reset_index()


def annotation_confidence(
    data,
    *,
    key="celltypist_probabilities",
    labels=None,
    groupby=None,
    min_score=0.5,
    min_margin=0.1,
    mod="gex",
):
    """Inspect top two model scores per cell. Works with independent class probabilities."""
    adata = modality(data, mod)
    scores = adata.obsm[key]
    if labels is None:
        labels = getattr(scores, "columns", None)
    if labels is None:
        raise ValueError("Supply class labels for an unnamed probability matrix")
    names_ = np.asarray(labels)
    values = np.asarray(scores, dtype=float)
    if (
        values.ndim != 2
        or values.shape[1] != len(names_)
        or len(names_) < 2
        or not pd.Index(names_).is_unique
        or not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 1
        or not 0 <= min_score <= 1
        or not 0 <= min_margin <= 1
    ):
        raise ValueError("Expected finite probabilities and thresholds in [0, 1] and unique labels")
    order = np.argsort(-values, axis=1, kind="stable")[:, :2]
    top, second = np.take_along_axis(values, order, axis=1).T
    out = pd.DataFrame(
        {
            "prediction": names_[order[:, 0]],
            "second": names_[order[:, 1]],
            "score": top,
            "margin": top - second,
            "uncertain": (top < min_score) | ((top - second) < min_margin),
        },
        index=adata.obs_names,
    )
    if groupby is not None:
        _group_keys(adata, groupby, None)
        out["cluster"] = adata.obs[groupby]
        freq = out.groupby(["cluster", "prediction"], observed=True).score.transform("size")
        out["agreement"] = freq / out.groupby("cluster", observed=True).score.transform("size")
    return out
