from __future__ import annotations

import pandas as pd

from .. import _logging as feedback
from .._core import dependency, modality, record, sync_obs
from .._device import run_scanpy


def score_genes(data, gene_sets, *, mod="gex", device=None, **kwargs):
    adata = modality(data, mod)
    kwargs.setdefault("use_raw", False)
    for name, genes in gene_sets.items():
        feedback.progress(f"Gene scoring | {name}")
        run_scanpy(adata, "tl", "score_genes", device=device,
                   gene_list=list(genes), score_name=name, **kwargs)
    sync_obs(data, mod)
    return data


def aucell(data, gene_list=None, *, network=None, mod="gex", use_raw=False, **kwargs):
    """Use decoupler 2.x AUCell; preserve native scores in obsm['score_aucell']."""
    dc = dependency("decoupler", "functional")
    adata = modality(data, mod)
    if network is None:
        if not gene_list:
            raise ValueError("Supply gene_list or a source/target network")
        network = pd.DataFrame({"source": "gene_set", "target": list(gene_list)})
    kwargs.setdefault("tmin", 1)
    dc.mt.aucell(adata, network, raw=use_raw, **kwargs)
    record(adata, "aucell", {"use_raw": use_raw}, backend="decoupler")
    scores = adata.obsm["score_aucell"]
    return scores.iloc[:, 0].tolist() if gene_list is not None else scores


def activity(data, network, *, method="ulm", mod="gex", use_raw=False, **kwargs):
    """Infer pathway or TF activities using an explicit decoupler network."""
    if method not in {"ulm", "mlm", "aucell", "ora", "gsva", "gsea", "viper", "zscore"}:
        raise ValueError("Unsupported decoupler activity method")
    dc = dependency("decoupler", "functional")
    adata = modality(data, mod)
    getattr(dc.mt, method)(adata, network, raw=use_raw, **kwargs)
    record(adata, f"activity_{method}", {"method": method, "use_raw": use_raw}, backend="decoupler")
    return adata.obsm[f"score_{method}"]
