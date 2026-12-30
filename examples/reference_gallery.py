"""Regenerate the single-cell reference panels with Python from the authors' example data."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

import cellscope as cs

GENES = [
    "Sox9",
    "Anxa2",
    "Bicc1",
    "Neurog3",
    "Hes6",
    "Fev",
    "Neurod1",
    "Rbp4",
    "Pyy",
    "Ins1",
    "Gcg",
    "Sst",
    "Ghrl",
]


def read_example(path, style):
    import rdata

    obj = rdata.read_rda(path)["pancreas_sub"]
    obs = vars(obj)["meta.data"].copy()
    assay = obj.assays["RNA"]
    if style == "scop":
        x = assay.layers["counts"]
        cells = assay.cells.to_pandas().index
        genes = assay.features.to_pandas().index
    else:
        x = assay.counts
        genes, cells = x.Dimnames
    if not obs.index.equals(pd.Index(cells)):
        raise ValueError("Matrix barcodes and annotation rows differ")
    matrix = sparse.csr_matrix((x.x, x.i, x.p), shape=tuple(x.Dim[::-1]))
    a = AnnData(matrix, obs=obs, var=pd.DataFrame(index=genes))
    if style == "scp":
        emb = vars(obj.reductions["UMAP"])["cell.embeddings"].to_pandas()
        a.obsm["X_umap"] = emb.loc[a.obs_names].to_numpy()
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    a.layers["lognorm"] = (sparse.diags(10000 / totals) @ matrix).log1p().tocsr()
    return a


def marker_genes(a):
    """Recompute ordered Wilcoxon markers for the individual-cell heatmap."""
    from scipy.stats import mannwhitneyu

    from cellscope.pl._reference import ordered

    x = a.layers["lognorm"].tocsc()
    linear = x.expm1()
    markers = []
    for group in ordered(a.obs.CellType):
        mask = a.obs.CellType.eq(group).to_numpy(dtype=bool)
        left, right = linear[mask], linear[~mask]
        fold = np.log2((np.asarray(left.sum(0)).ravel() + 1) / left.shape[0]) - np.log2(
            (np.asarray(right.sum(0)).ravel() + 1) / right.shape[0]
        )
        detect = np.maximum(
            np.asarray((left > 0).mean(0)).ravel(), np.asarray((right > 0).mean(0)).ravel()
        )
        ix = np.flatnonzero((fold > 1) & (detect >= 0.1))
        p = np.ones(len(ix))
        for start in range(0, len(ix), 256):
            sl = slice(start, start + 256)
            v = x[:, ix[sl]].toarray()
            p[sl] = mannwhitneyu(v[mask], v[~mask], axis=0, method="asymptotic").pvalue
        order = np.argsort(p, kind="stable")
        selected = ix[order[p[order] * a.n_vars < 0.05]]
        markers.extend(a.var_names[selected])
    return list(dict.fromkeys(markers))


def render(a, style, out):
    prefix = "SCP" if style == "scp" else "scop"

    def save(plot, example):
        stem = out / f"{prefix}-{example}"
        fig = np.asarray(plot).flat[0].figure
        fig.savefig(stem.with_suffix(".png"), dpi=200, facecolor="white")
        fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)
        print(stem.name, flush=True)

    group = "SubCellType"
    if style == "scp":
        for i, opts in [
            (1, {}),
            (2, {"frameon": False}),
            (7, {"labels": "number"}),
            (10, {"labels": "name"}),
        ]:
            save(cs.pl.cell_dim(a, color=group, **opts), f"CellDimPlot-{i}")
        for i, opts in [(1, {}), (2, {"cutoff": -np.inf}), (3, {"frameon": False})]:
            save(cs.pl.cell_dim(a, color="G2M_score", **opts), f"FeatureDimPlot-{i}")
    common = {"groupby": group, "style": style}
    layer = "lognorm" if style == "scop" else None
    stat = cs.pl.cell_stat(a, stat="Phase", **common)
    stat.cellscope_counts.to_csv(out / f"{prefix}-phase-counts.csv")
    save(stat, "CellStatPlot-1")
    save(cs.pl.cell_stat(a, stat="Phase", kind="count", **common), "CellStatPlot-3")
    if style == "scop":
        save(
            cs.pl.cell_stat(
                a,
                stat="Phase",
                kind="count",
                background="CellType",
                palette="Set1",
                label=False,
                **common,
            ),
            "CellStatPlot-4",
        )
        save(cs.pl.cell_stat(a, stat="Phase", label=False, style="scop"), "CellStatPlot-5")
    save(cs.pl.cell_density(a, "Sox9", layer=layer, **common), "CellDensityPlot-1")
    for i, kind in [(1, "violin"), (3, "box"), (5, "dot")]:
        if i == 5 and style == "scp":
            continue
        save(
            cs.pl.feature_stat(a, ["G2M_score", "Fev"], kind=kind, layer=layer, **common),
            f"FeatureStatPlot-{i}",
        )
    panels = cs.pl.group_heatmap(
        a, GENES, groupby=["CellType", "SubCellType"], normalize=True, style=style
    )
    for key, panel in zip(["CellType", "SubCellType"], panels):
        panel.cellscope_means.to_csv(out / f"{prefix}-{key}-means.csv")
    save(panels, "GroupHeatmap-1")
    if style == "scop":
        import scanpy as sc

        sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor="seurat_v3")
        sim = cs.pl.cell_cor_heatmap(
            a, features=a.var_names[a.var.highly_variable], layer="lognorm", **common
        )
        sim.cellscope_table.to_csv(out / "scop-cosine.csv")
        save(sim, "CellCorHeatmap-1")
    else:
        pairs = cs.pl.feature_cor(
            a, ["Neurog3", "Hes6", "Fev", "Neurod1", "Rbp4", "Pyy"], layer="lognorm", **common
        )
        pairs[0, 0].cellscope_table.to_csv(out / "SCP-pearson.csv")
        save(pairs, "FeatureCorPlot-1")
    markers = marker_genes(a)
    heat = cs.pl.feature_heatmap(
        a, markers, groupby="CellType", split_by="Phase", style=style, normalize=True
    )
    pd.Series(markers, name="gene").to_csv(out / f"{prefix}-markers.csv", index=False)
    save(heat, "FeatureHeatmap-1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scp", type=Path, required=True)
    parser.add_argument("--scop", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("reference"))
    args = parser.parse_args()
    args.outdir.mkdir(exist_ok=True, parents=True)
    for style in ("scp", "scop"):
        render(read_example(getattr(args, style), style), style, args.outdir)
