"""Generate a reproducible gallery using synthetic data and the base Python install."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

import cellscope as cs


def demo_data():
    rng = np.random.default_rng(12)
    obj = cs.io.toy_rna(n_cells=4800, n_genes=80)
    n = len(obj)
    sample = np.repeat(np.arange(12), 400)
    condition = sample % 2
    cell_types = ["T cell", "B cell", "Monocyte", "NK cell", "DC", "Plasma"]
    probs = [[0.24, 0.22, 0.21, 0.16, 0.1, 0.07], [0.37, 0.16, 0.18, 0.16, 0.07, 0.06]]
    labels = np.concatenate([rng.choice(6, size=400, p=probs[i % 2]) for i in range(12)])
    obj.obs["condition"] = pd.Categorical(
        np.where(condition, "Post", "Pre"), categories=["Pre", "Post"]
    )
    obj.obs["donor_id"] = [f"D{i // 2 + 1}" for i in sample]
    obj.obs["sample_id"] = [f"S{i + 1:02d}" for i in sample]
    obj.obs["cell_type"] = pd.Categorical(np.take(cell_types, labels), categories=cell_types)
    obj.obs["lineage"] = np.where(labels < 3, "A", "B")
    time = rng.random(n)
    obj.obs["pseudotime"] = time
    centers = np.array([[0, 1], [3.5, 0.1], [-2.5, -1.2], [1.7, -1.45], [-2, 2], [4.2, 1.9]])
    coords = rng.normal(size=(n, 2)) * [0.66, 0.37]
    coords[:, 1] += 0.42 * np.sin(coords[:, 0] * 1.9 + labels)
    obj.obsm["X_umap"] = centers[labels] + coords
    rates = np.full(obj.shape, 0.55)
    for i in range(6):
        rates[labels == i, 2 * i + 1 : 2 * i + 3] += 4
    rates[:, 1] += condition * (labels == 0) * 3
    for i in range(12):
        rates[:, 13 + i] += 6 * np.exp(-(((time - i / 12 - 0.07 * (labels >= 3)) / 0.18) ** 2))
    obj.layers["counts"] = sparse.csr_matrix(rng.poisson(rates))
    obj.X = obj.layers["counts"].copy()
    cs.pp.normalize(obj)
    return obj


def main(folder, paired_de=False):
    folder.mkdir(exist_ok=True, parents=True)
    data = demo_data()
    opts = {"outdir": folder, "formats": ("png", "pdf"), "dpi": 145}
    meta = {"condition_col": "condition", "donor_col": "donor_id"}
    counts = cs.tl.cell_composition(data, groupby="cell_type", **meta)
    samples = cs.tl.sample_expression(data, ["G1", "G2"], min_cells=15, **meta)
    samples.to_csv(folder / "sample_expression.csv", index=False)
    counts.to_csv(folder / "composition.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), layout="constrained", height_ratios=[1, 1.15])
    cs.pl.split_embedding(data, split_by="condition", labels=True, ax=axes[0, :2], size=5)
    cs.pl.sample_plot(counts, group="T cell", order=["Pre", "Post"], ax=axes[0, 2], **meta)
    cs.pl.feature_distribution(data, "G1", ax=axes[1, 0])
    cs.pl.sample_plot(
        samples,
        group="T cell",
        gene="G1",
        value="cpm",
        order=["Pre", "Post"],
        ax=axes[1, 1],
        **meta,
    )
    cs.pl.group_heatmap(data, [f"G{i}" for i in range(1, 13)], ax=axes[1, 2])
    fig.suptitle(
        "CellScope    /    Paired samples     ·     Simulated data",
        fontsize=15,
        weight="bold",
        color="#213547",
    )
    for ext in opts["formats"]:
        fig.savefig(folder / f"overview.{ext}", dpi=145, bbox_inches="tight")
    cs.pl.split_embedding(
        data, features=["G1", "G3"], split_by="condition", filename="features", **opts
    )
    cs.pl.group_heatmap(
        data,
        {"T": ["G1", "G2"], "B": ["G3", "G4"], "Mono": ["G5", "G6"]},
        annotations=["condition"],
        sample_col="sample_id",
        filename="markers",
        **opts,
    )
    trends = cs.tl.dynamic_features(
        data, [f"G{i}" for i in range(13, 25)], pseudotime="pseudotime", branch="lineage"
    )
    cs.pl.dynamic_heatmap(trends, branch="A", filename="dynamics", **opts)
    cs.pl.dynamic_plot(trends, features=["G14", "G18", "G22"], filename="trends", **opts)
    cs.pl.cluster_tree(data, ["lineage", "cell_type"], filename="overlap", **opts)
    if paired_de:
        de, _, _ = cs.tl.pseudobulk_de(
            data,
            design="~ donor_id + condition",
            contrast=("condition", "Post", "Pre"),
            metadata_cols=["donor_id"],
            min_cells=15,
            de_kwargs={"n_cpus": 1},
        )
        de.to_csv(folder / "paired_de.csv", index=False)
        cs.tl.de_summary(de).to_csv(folder / "patterns.csv", index=False)
        tests = cs.tl.composition_test(counts, comparison="Post", reference="Pre", **meta)
        fig, axes = plt.subplots(2, 2, figsize=(10, 8.5), layout="constrained")
        cs.pl.volcano(de, group="T cell", top_n=3, min_effect=0.4, ax=axes[0, 0])
        cs.pl.ma_plot(de, group="T cell", ax=axes[0, 1])
        cs.pl.effect_heatmap(de, top_n=10, ax=axes[1, 0])
        cs.pl.composition_effects(tests, comparison="Post", reference="Pre", ax=axes[1, 1])
        fig.suptitle(
            "CellScope    /    Post vs Pre     ·     Simulated data",
            fontsize=15,
            weight="bold",
            color="#213547",
        )
        for ext in opts["formats"]:
            fig.savefig(folder / f"paired_de.{ext}", dpi=145, bbox_inches="tight")
    plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("gallery"))
    parser.add_argument(
        "--paired-de", action="store_true", help="Also run the optional PyDESeq2 example"
    )
    args = parser.parse_args()
    main(args.folder, args.paired_de)
