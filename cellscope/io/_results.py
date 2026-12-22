"""Extract tabular results without depending on a plotting backend."""

from importlib import resources

from .. import _data
from .._core import modality


def obs_df(data, keys=None, *, mod="gex"):
    obs = modality(data, mod).obs
    return (obs if keys is None else obs.loc[:, list(keys)]).copy()


def markers_df(data, *, mod="gex", key="rank_genes_groups", group=None, **kwargs):
    import scanpy as sc

    adata = modality(data, mod)
    entry = adata.uns.get("cellscope", {}).get(key, {})
    if "table" in entry:
        if kwargs:
            raise ValueError("Filter canonical marker tables explicitly after extraction")
        table = entry["table"]
        return (table if group is None else table[table["group"].eq(str(group))]).copy()
    return sc.get.rank_genes_groups_df(adata, group=group, key=key, **kwargs)


def de_df(data, *, mod="gex", key="differential_expression", group=None):
    """Extract a copied canonical marker or pseudobulk differential result table."""
    table = modality(data, mod).uns["cellscope"][key]["table"]
    return (table if group is None else table[table["group"].eq(str(group))]).copy()


def result(data, key, *, mod="gex"):
    """Return a stored result/provenance entry."""
    import copy

    return copy.deepcopy(modality(data, mod).uns["cellscope"][key])


def read_json(filename: str, encoding="utf-8"):
    import json

    with resources.files(_data).joinpath(filename).open(encoding=encoding) as stream:
        return json.load(stream)


def to_bulkscope(pdata, *, group=None, assay_id, feature_id_type):
    """Export one cs.tl.pseudobulk population as a labelled bulk RNA assay."""
    from .._core import counts, dependency

    params = result(pdata, "pseudobulk")["params"]
    sample, groups = params["sample_col"], params["groups_col"]
    if groups is not None:
        if group is None:
            raise ValueError("Select one pseudobulk group")
        subset = pdata[pdata.obs[groups].eq(group)].copy()
    elif group is not None:
        raise ValueError("This pseudobulk has no grouping column")
    else:
        subset = pdata.copy()
    ids = subset.obs[sample]
    if subset.n_obs == 0 or ids.isna().any() or ids.astype(str).duplicated().any():
        raise ValueError("Expected one nonempty profile per sample")
    counts(subset, None)
    subset.obs_names = ids.astype(str).to_numpy()
    bs = dependency("bulkscope", "enrichment")
    out = bs.multi.assay(subset.to_df(), subset.obs, modality="rna", scale="counts",
                         feature_id_type=feature_id_type, assay_id=assay_id,
                         source="cellscope.pseudobulk")
    out.var = subset.var.copy()
    out.uns["bulkscope"].update(population=str(group) if group is not None else "all",
                               aggregation=params)
    return out
