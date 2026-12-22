"""bulkscope-backed enrichment, gene-set scoring and activity bridges.

cellscope keeps ownership of its canonical DE tables and storage layout. These
adapters select a single contrast, map gene identifiers, delegate the numerical
work to ``bulkscope`` (``mr.tl``), and record provenance plus the
result table under ``uns['cellscope'][key_added]``.
"""

from __future__ import annotations

from sys import maxsize

import numpy as np
import pandas as pd
from scipy import sparse

from .._core import dependency, modality, record

_DIRECTIONS = {"both", "up", "down"}
_DE_COLUMNS = ("gene", "log2FoldChange", "pvalue", "padj")


def _mr(extra="enrichment"):
    return dependency("bulkscope", extra)


def _result_table(adata, key):
    entry = adata.uns.get("cellscope", {}).get(key)
    if not isinstance(entry, dict) or "table" not in entry:
        raise KeyError(f"cellscope result {key!r} with a stored table was not found")
    table = entry["table"]
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"cellscope result {key!r} does not contain a DataFrame table")
    return table.copy()


def _select_contrast(table, *, group=None, comparison=None, reference=None):
    if not set(_DE_COLUMNS).issubset(table.columns):
        raise ValueError("DE tables require gene, log2FoldChange, pvalue and padj columns")
    selected = table
    for column, value in (
        ("group", group),
        ("comparison", comparison),
        ("reference", reference),
    ):
        if value is None:
            continue
        if column not in selected.columns:
            raise ValueError(f"DE table has no {column!r} column to filter")
        selected = selected.loc[selected[column].astype(str).eq(str(value))]
    if selected.empty:
        raise ValueError("No DE rows match the requested contrast")
    columns = [col for col in ("group", "comparison", "reference") if col in selected.columns]
    combinations = selected[columns].drop_duplicates()
    if len(combinations) > 1:
        raise ValueError("DE table contains multiple contrasts; specify group/comparison/reference")
    meta = {col: str(combinations.iloc[0][col]) for col in columns}
    return selected.reset_index(drop=True), meta


def _mapped(frame, adata, gene_id_col):
    mapped = frame["gene"].astype(str)
    if gene_id_col is not None:
        if gene_id_col not in adata.var:
            raise KeyError(f"Gene annotation {gene_id_col!r} is missing from var")
        lookup = adata.var[gene_id_col]
        values = frame["gene"].astype(str).map(lookup)
        if values.dropna().empty:
            raise ValueError("No DE genes map to the requested identifier column")
        mapped = values.fillna("").astype(str)
    frame = frame.assign(_mapped=np.asarray(mapped, dtype=object))
    return frame.loc[frame["_mapped"].ne("")]


def _unit(selected):
    if "unit" in selected.columns and selected["unit"].notna().any():
        return str(selected["unit"].iloc[0])
    return None


def ora(
    data,
    *,
    gene_sets,
    key="differential_expression",
    group=None,
    comparison=None,
    reference=None,
    direction="both",
    alpha=0.05,
    lfc_threshold=0.0,
    gene_id_col=None,
    min_size=1,
    max_size=maxsize,
    resource_version=None,
    organism="Human",
    key_added="ora",
    mod="gex",
):
    """Run over-representation analysis for one cellscope DE contrast.

    Selects a single contrast from ``uns['cellscope'][key]['table']`` using
    ``group``, ``comparison`` and ``reference``, treats genes with a finite
    adjusted p-value as the tested background, and labels up/down genes with
    the same thresholds as bulkscope. Gene sets are resolved by ``bulkscope.tl.ora``.
    The result is stored in ``uns['cellscope'][key_added]`` with a copy of the
    table and the resolved resource provenance. ``unit='cell'`` tables are
    exploratory marker statistics; confirm condition effects with pseudobulk DE.
    """
    mr = _mr()
    adata = modality(data, mod)
    if direction not in _DIRECTIONS:
        raise ValueError("direction must be 'both', 'up' or 'down'")
    if not 0 < alpha < 1 or lfc_threshold < 0:
        raise ValueError("Use 0 < alpha < 1 and lfc_threshold >= 0")
    table_source = _result_table(adata, key)
    selected, contrast = _select_contrast(
        table_source, group=group, comparison=comparison, reference=reference
    )
    selected = _mapped(selected, adata, gene_id_col)
    if selected.empty:
        raise ValueError("No DE genes map to usable gene identifiers")
    padj = pd.to_numeric(selected["padj"], errors="coerce")
    lfc = pd.to_numeric(selected["log2FoldChange"], errors="coerce")
    tested_mask = padj.notna() & padj.between(0, 1)
    eligible = selected.loc[tested_mask].copy()
    eligible["_padj"] = padj[tested_mask]
    eligible["_lfc"] = lfc[tested_mask]
    universe = sorted(set(eligible["_mapped"]))
    if not universe:
        raise ValueError("No tested genes with adjusted p-values are available for enrichment")
    significant = eligible["_padj"].lt(alpha)
    up = eligible.loc[significant & eligible["_lfc"].gt(lfc_threshold), "_mapped"]
    down = eligible.loc[significant & eligible["_lfc"].lt(-lfc_threshold), "_mapped"]
    if direction == "both":
        genes = sorted(set(up) | set(down))
    else:
        genes = sorted(set(up if direction == "up" else down))
    table = mr.tl.ora(
        genes,
        universe=universe,
        gene_sets=gene_sets,
        resource_version=resource_version,
        organism=organism,
        min_size=min_size,
        max_size=max_size,
    )
    params = {
        **dict(getattr(table, "attrs", {}).get("bulkscope", {}) or {}),
        "source_key": key,
        "contrast": contrast,
        "direction": direction,
        "alpha": float(alpha),
        "lfc_threshold": float(lfc_threshold),
        "gene_id_col": gene_id_col,
        "unit": _unit(selected),
        "n_tested": len(eligible),
        "n_up": int(up.size),
        "n_down": int(down.size),
        "n_selected_genes": len(genes),
    }
    record(adata, key_added, params, backend="bulkscope")
    adata.uns["cellscope"][key_added]["table"] = table.copy()
    table.attrs["bulkscope"] = dict(params)
    return table


def gsea(
    data,
    *,
    gene_sets,
    key="differential_expression",
    group=None,
    comparison=None,
    reference=None,
    score="log2FoldChange",
    gene_id_col=None,
    resource_version=None,
    organism="Human",
    seed=0,
    duplicate_policy="error",
    min_size=None,
    max_size=None,
    backend_options=None,
    return_profiles=False,
    key_added="gsea",
    mod="gex",
):
    """Run preranked GSEA over one cellscope DE contrast.

    The full finite ``score`` column (``log2FoldChange`` by default) ranks
    tested and untested rows without pre-filtering by significance. Profiles
    are stored in ``uns['cellscope'][key_added]['profiles']`` for running-score
    and ridge plots; ``return_profiles=True`` also returns them.
    """
    mr = _mr()
    adata = modality(data, mod)
    selected, contrast = _select_contrast(
        _result_table(adata, key), group=group, comparison=comparison, reference=reference
    )
    selected = _mapped(selected, adata, gene_id_col)
    if score not in selected.columns:
        raise KeyError(f"DE table has no score column {score!r}")
    values = pd.to_numeric(selected[score], errors="coerce")
    keep = values.notna() & np.isfinite(values.to_numpy(dtype=float))
    selected = selected.loc[keep]
    values = values.loc[keep]
    if selected.empty:
        raise ValueError("No finite ranking values are available for GSEA")
    rank = pd.Series(
        values.to_numpy(dtype=float),
        index=selected["_mapped"].to_numpy(),
        name=str(score),
    )
    table, profiles = mr.tl.gsea(
        rank,
        gene_sets=gene_sets,
        resource_version=resource_version,
        organism=organism,
        seed=seed,
        duplicate_policy=duplicate_policy,
        min_size=min_size,
        max_size=max_size,
        backend_options=backend_options,
        return_profiles=True,
    )
    params = {
        **dict(getattr(table, "attrs", {}).get("bulkscope", {}) or {}),
        "source_key": key,
        "contrast": contrast,
        "score": score,
        "gene_id_col": gene_id_col,
        "unit": _unit(selected),
        "n_ranked": len(rank),
    }
    record(adata, key_added, params, backend="bulkscope")
    adata.uns["cellscope"][key_added]["table"] = table.copy()
    adata.uns["cellscope"][key_added]["profiles"] = profiles
    table.attrs["bulkscope"] = dict(params)
    if return_profiles:
        return table, profiles
    return table


def score_gene_sets(
    data,
    gene_sets,
    *,
    method="ssgsea",
    layer=None,
    gene_id_col=None,
    resource_version=None,
    organism="Human",
    seed=0,
    key_added=None,
    backend_options=None,
    mod="gex",
):
    """Score every cell with ssGSEA or GSVA through ``mr.tl.score_gene_sets``.

    Uses the normalized expression matrix in ``X`` or an explicit normalized
    ``layer`` (letter ``counts`` is rejected). Scores are stored as a
    cells x terms DataFrame in ``obsm[key_added]`` and provenance is recorded
    in ``uns['cellscope'][key_added]``.
    """
    mr = _mr()
    adata = modality(data, mod)
    if method not in {"ssgsea", "gsva"}:
        raise ValueError("method must be ssgsea or gsva")
    if layer == "counts":
        raise ValueError("Normalize expression before gene-set scoring")
    matrix = adata.X if layer is None else adata.layers[layer]
    values = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    values = values.astype(float)
    if not np.isfinite(values).all():
        raise ValueError("Expression values must be finite")
    genes = adata.var_names.astype(str)
    if gene_id_col is not None:
        if gene_id_col not in adata.var:
            raise KeyError(f"Gene annotation {gene_id_col!r} is missing from var")
        mapped = adata.var[gene_id_col].astype("string")
        if mapped.dropna().empty:
            raise ValueError("No genes map to the requested identifier column")
        genes = mapped.fillna("").astype(str).to_numpy()
    expression = pd.DataFrame(np.asarray(values).T, index=genes, columns=adata.obs_names)
    expression = expression.loc[expression.index.astype(str) != ""]
    if expression.empty:
        raise ValueError("No mapped genes remain for gene-set scoring")
    scores = mr.tl.score_gene_sets(
        expression,
        gene_sets=gene_sets,
        method=method,
        resource_version=resource_version,
        organism=organism,
        seed=seed,
        backend_options=backend_options,
    )
    params = dict(scores.attrs.get("bulkscope", {}) or {})
    key_added = key_added or f"score_{method}"
    adata.obsm[key_added] = scores
    record(
        adata,
        key_added,
        {**params, "layer": layer, "gene_id_col": gene_id_col},
        backend="bulkscope",
    )
    return scores


def network(
    name,
    *,
    organism="human",
    resource_name=None,
    resource_version=None,
    use_cache=True,
    **options,
):
    """Fetch a decoupler network resource through ``mr.tl.network``."""
    mr = _mr("functional")
    return mr.tl.network(
        name,
        organism=organism,
        resource_name=resource_name,
        resource_version=resource_version,
        use_cache=use_cache,
        **options,
    )


def consensus_activity(
    data,
    network,
    *,
    methods=("ulm", "mlm", "viper", "aucell"),
    layer=None,
    resource_version=None,
    key_added="activity_consensus",
    backend_options=None,
    mod="gex",
):
    """Combine decoupler activity methods through ``mr.tl.consensus_activity``.

    Consumes normalized expression from ``X`` or ``layer`` (``counts`` is
    rejected). Scores and adjusted p-values are copied to ``obsm`` and the
    resolved parameters are recorded in ``uns['cellscope'][key_added]``.
    """
    mr = _mr("functional")
    adata = modality(data, mod)
    if layer == "counts":
        raise ValueError("Normalize expression before activity scoring")
    result = mr.tl.consensus_activity(
        adata,
        network,
        methods=methods,
        layer=layer,
        input_type="log_expression",
        resource_version=resource_version,
        key_added=key_added,
        copy=True,
        backend_options=backend_options,
    )
    adata.obsm[key_added] = result.obsm[key_added]
    if f"{key_added}_padj" in result.obsm:
        adata.obsm[f"{key_added}_padj"] = result.obsm[f"{key_added}_padj"]
    params = dict(result.uns["bulkscope"][key_added]["parameters"])
    record(adata, key_added, params, backend="decoupler")
    return adata.obsm[key_added]


def activity_de(
    data,
    *,
    groupby,
    activity_key="activity_ulm",
    method="wilcoxon",
    paired=False,
    correction="none",
    comparisons=None,
    order=None,
    alternative="two-sided",
    equal_var=False,
    key_added=None,
    mod="gex",
):
    """Compare every activity feature between groups via mRNA pairwise tests."""
    mr = _mr("functional")
    adata = modality(data, mod)
    key = key_added or f"{activity_key}_de"
    table = mr.tl.activity_de(
        adata,
        groupby=groupby,
        activity_key=activity_key,
        method=method,
        paired=paired,
        correction=correction,
        comparisons=comparisons,
        order=order,
        alternative=alternative,
        equal_var=equal_var,
        key_added=key,
        copy=True,
    )
    record(
        adata,
        key,
        {
            "activity_key": activity_key,
            "groupby": groupby,
            "method": table["method"].iloc[0],
            "paired": bool(paired),
            "correction": table["correction"].iloc[0],
            "comparisons": [
                [str(first), str(second)]
                for first, second in zip(table["group1"], table["group2"], strict=True)
            ]
            if comparisons is not None
            else None,
            "order": [str(level) for level in order] if order is not None else None,
            "alternative": alternative,
            "equal_var": bool(equal_var),
            "n_features": int(table["feature"].nunique()),
        },
        backend="bulkscope",
    )
    adata.uns["cellscope"][key]["table"] = table.copy()
    return table
