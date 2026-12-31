"""Compare existing effects without changing their statistical units."""

import numpy as np
import pandas as pd

from .._core import _labels, modality
from ._summaries import de_summary, names, select_result


def effect_patterns(
    results,
    *,
    feature="gene",
    effect="log2FoldChange",
    adjusted="padj",
    comparison=None,
    reference=None,
    alpha=0.05,
    min_effect=0,
):
    """Return annotated effects and an explicit missing/tested grid for one contrast.

    For GSEA use feature='Term', effect='NES' and the original adjusted column.
    No p-values are combined or re-adjusted.
    """
    t = select_result(results, comparison=comparison, reference=reference, multi=True)
    for c in [effect, adjusted]:
        t[c] = pd.to_numeric(t[c], errors="raise").astype(float)
    summary = de_summary(
        t, feature=feature, effect=effect, pvalue=adjusted, alpha=alpha, min_effect=min_effect
    )
    grid = pd.MultiIndex.from_product(
        [t[feature].unique(), t.group.unique()], names=[feature, "group"]
    )
    out = t.set_index([feature, "group"])[[effect, adjusted]].reindex(grid).reset_index()
    out.columns = ["feature", "group", "effect", "adjusted"]
    out["tested"] = np.isfinite(out.effect) & np.isfinite(out.adjusted)
    out["hit"] = (
        out.tested & out.adjusted.le(alpha) & out.effect.abs().ge(min_effect) & out.effect.ne(0)
    )
    out["pattern"] = out.feature.map(summary.set_index(feature).pattern)
    for col in ("comparison", "reference", "method", "unit"):
        if col in t:
            out[col] = t[col].iloc[0]
    out.attrs.update(effect=effect, adjusted=adjusted, alpha=alpha, min_effect=min_effect)
    return out


def communication_recurrence(
    table,
    *,
    sample_col="sample_id",
    score="magnitude_rank",
    threshold=0.05,
    lower_better=True,
    samples=None,
):
    """Count sample support for directed LIANA pairs. Missing tests remain missing."""
    keys = ["source", "target", "ligand_complex", "receptor_complex"]
    ids = keys + [sample_col]
    t = table[ids + [score]].copy()
    if (
        t.empty
        or t[ids].isna().any().any()
        or t.duplicated(ids).any()
        or not np.isfinite(threshold)
    ):
        raise ValueError("Expected one score per sample and directed interaction")
    cohort = names(
        table.attrs.get("samples", t[sample_col].unique()) if samples is None else samples
    )
    if not t[sample_col].isin(cohort).all():
        raise ValueError("Sample list omits observed samples")
    v = pd.to_numeric(t[score], errors="raise").astype(float)
    if np.isinf(v).any():
        raise ValueError("Invalid communication scores")
    t["value"] = v
    t["hit"] = v.le(threshold) if lower_better else v.ge(threshold)
    out = (
        t.groupby(keys, observed=True, sort=False)
        .agg(n_tested=("value", "count"), n_hits=("hit", "sum"), median_score=("value", "median"))
        .reset_index()
    )
    out["n_samples"] = len(cohort)
    out["coverage"] = out.n_tested / len(cohort)
    out["recurrence"] = out.n_hits / out.n_tested.replace(0, np.nan)
    out.attrs.update(score=score, threshold=threshold, lower_better=lower_better)
    return out


def regulon_summary(data, *, groupby, sample_key, key="X_regulon_auc", regulons=None, mod="gex"):
    """Average regulon activity within each sample and group before equal-sample averaging."""
    a = modality(data, mod)
    scores = a.obsm[key]
    cols = names(
        scores.columns
        if regulons is None and isinstance(scores, pd.DataFrame)
        else ([] if regulons is None else regulons)
    )
    if isinstance(scores, pd.DataFrame):
        scores = scores.loc[:, cols]
    x = np.asarray(scores, dtype=float)
    if x.shape != (len(a), len(cols)) or not np.isfinite(x).all():
        raise ValueError("Supply a finite activity matrix with named regulons")
    index = pd.MultiIndex.from_arrays(
        [_labels(a, sample_key), _labels(a, groupby)], names=["sample", "group"]
    )
    means = pd.DataFrame(x, index=index, columns=cols).groupby(level=[0, 1]).mean()
    out = means.reset_index().melt(
        id_vars=["sample", "group"], var_name="regulon", value_name="activity"
    )
    g = out.groupby(["group", "regulon"], observed=True).activity
    out["mean_activity"] = g.transform("mean")
    out["n_samples"] = g.transform("size")
    return out


def milo_results(data, *, alpha=0.1, effect="logFC", adjusted="SpatialFDR"):
    """Extract Pertpy neighborhood effects with graph coordinates, retaining missing tests."""
    a = data.mod["milo"] if hasattr(data, "mod") else data
    coords = np.asarray(a.varm["X_milo_graph"], dtype=float)
    if coords.ndim != 2 or coords.shape[1] < 2 or not np.isfinite(coords[:, :2]).all():
        raise ValueError("Expected two finite neighborhood coordinates")
    out = a.var[[effect, adjusted]].astype(float).copy()
    out.columns = ["effect", "spatial_fdr"]
    if not 0 < alpha <= 1 or not out.spatial_fdr.dropna().between(0, 1).all():
        raise ValueError("Check alpha and SpatialFDR")
    out[["x", "y"]] = coords[:, :2]
    out["tested"] = np.isfinite(out.effect) & np.isfinite(out.spatial_fdr)
    out["significant"] = out.tested & out.spatial_fdr.le(alpha)
    out["size"] = a.var.get("Nhood_size", 1)
    return out


def coda_results(effects, *, credible, effect="Final Parameter", covariate=None):
    """Align one scCODA coefficient per cell type with explicit posterior decisions.

    Pass a cell-type indexed effect table and a boolean Series from the fitted
    model. For a multi-indexed table select the covariate in its first level.
    """
    if isinstance(effects.index, pd.MultiIndex):
        if covariate is None:
            raise ValueError("Select a covariate")
        effects = effects.xs(covariate, level=0)
    if isinstance(credible, pd.Series) and isinstance(credible.index, pd.MultiIndex):
        credible = credible.xs(covariate, level=0)
    if (
        effects.empty
        or not effects.index.is_unique
        or not isinstance(credible, pd.Series)
        or not credible.index.is_unique
        or not pd.api.types.is_bool_dtype(credible)
    ):
        raise ValueError("Use unique cell types and indexed boolean credible effects")
    out = effects.copy()
    out["effect"] = out[effect].astype(float)
    out["credible"] = credible.reindex(out.index)
    if out.credible.isna().any() or not np.isfinite(out.effect).all():
        raise ValueError("Each cell type needs a finite estimate and posterior decision")
    out.attrs.update(covariate=covariate, effect=effect)
    return out


def communication_by_sample(data, *, groupby, sample_col="sample_id", mod="gex", **kwargs):
    """Run the LIANA wrapper on independent sample copies and retain the full cohort."""
    from ._communication import communication

    a = modality(data, mod)
    _labels(a, groupby)
    _labels(a, sample_col)
    samples = a.obs[sample_col]
    cohort = list(pd.unique(samples))
    results = []
    for sample in cohort:
        part = a[samples.eq(sample).to_numpy()].copy()
        scores = communication(part, groupby=groupby, **kwargs).copy()
        if sample_col in scores:
            raise ValueError("Use a sample column distinct from the communication result columns")
        scores[sample_col] = sample
        results.append(scores)
    out = pd.concat(results, ignore_index=True)
    out.attrs["samples"] = cohort
    return out
