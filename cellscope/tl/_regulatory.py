from __future__ import annotations

import numpy as np

from .._core import dependency, modality, record


def grn(data, *, tf_names, mod="gex", layer=None, method="grnboost2", **kwargs):
    """Infer expression-based TF edges with Arboreto; return its native edge table.

    Use scenic_regulons for motif pruning, then regulon_activity or
    cellscope.tl.aucell/activity for network scores. Arboreto uses a dense matrix.
    """
    module = dependency("arboreto.algo", "grn")
    adata = modality(data, mod)
    if method not in {"grnboost2", "genie3"}:
        raise ValueError("method must be 'grnboost2' or 'genie3'")
    matrix = adata.X if layer is None else adata.layers[layer]
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    table = getattr(module, method)(
        expression_data=matrix, gene_names=list(adata.var_names), tf_names=list(tf_names), **kwargs
    )
    record(adata, "grn", {"layer": layer, "method": method}, backend="arboreto")
    return table


def scenic_regulons(
    data,
    adjacencies,
    *,
    ranking_databases,
    motif_annotations,
    mod="gex",
    layer=None,
    module_kwargs=None,
    prune_kwargs=None,
):
    """Prune expression edges with pySCENIC motifs; return motif table and regulons.

    ranking_databases maps database labels to local cisTarget Feather paths.
    The gene identifiers and genome build must match the expression and motifs.
    Uses dense expression; no reference database is downloaded automatically.
    """
    from pathlib import Path

    import pandas as pd

    try:
        utils = dependency("pyscenic.utils", "grn")
        prune = dependency("pyscenic.prune", "grn")
    except AttributeError as error:
        if "numpy" not in str(error) or "object" not in str(error):
            raise
        raise ImportError(
            "Installed pySCENIC uses removed NumPy aliases. Install its corrected "
            "official source revision; see docs/rna_methods.md."
        ) from error
    rnkdb = dependency("ctxcore.rnkdb", "grn")
    adata = modality(data, mod)
    if not {"TF", "target", "importance"}.issubset(adjacencies.columns):
        raise ValueError("adjacencies requires Arboreto TF, target and importance columns")
    if not ranking_databases:
        raise ValueError("Provide at least one local cisTarget ranking database")
    paths = [*ranking_databases.values(), motif_annotations]
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    dbs = [
        rnkdb.FeatherRankingDatabase(fname=str(path), name=name)
        for name, path in ranking_databases.items()
    ]
    matrix = adata.X if layer is None else adata.layers[layer]
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    expression = pd.DataFrame(matrix, index=adata.obs_names, columns=adata.var_names)
    modules = list(utils.modules_from_adjacencies(adjacencies, expression, **(module_kwargs or {})))
    motifs = prune.prune2df(dbs, modules, str(motif_annotations), **(prune_kwargs or {}))
    regulons = prune.df2regulons(motifs)
    record(
        adata,
        "scenic_regulons",
        {"layer": layer, "databases": list(ranking_databases)},
        backend="pyscenic",
    )
    return motifs, regulons


def regulon_activity(data, regulons, *, mod="gex", layer=None, key_added="X_regulon_auc", **kwargs):
    """Score native pySCENIC regulons with its AUCell implementation."""
    import pandas as pd

    backend = dependency("pyscenic.aucell", "grn")
    adata = modality(data, mod)
    matrix = adata.X if layer is None else adata.layers[layer]
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    expression = pd.DataFrame(matrix, index=adata.obs_names, columns=adata.var_names)
    table = backend.aucell(expression, regulons, **kwargs).reindex(adata.obs_names)
    adata.obsm[key_added] = table
    record(adata, key_added, {"layer": layer, "regulons": list(table.columns)}, backend="pyscenic")
    return table
