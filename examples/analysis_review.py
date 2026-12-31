"""Generate diagnostic panels from SCP pancreas counts and a separate simulation."""

import argparse
from itertools import chain
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from python_gallery import demo_data
from reference_gallery import read_example
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import kneighbors_graph

import cellscope as cs


def pancreas(path, out):
    a = read_example(path, "scp")
    group = "SubCellType"
    markers = {
        "Ductal": ["Sox9", "Bicc1"],
        "Ngn3 low EP": ["Anxa2"],
        "Ngn3 high EP": ["Neurog3", "Hes6"],
        "Pre-endocrine": ["Fev"],
        "Alpha": ["Gcg"],
        "Beta": ["Ins1"],
        "Delta": ["Sst"],
        "Epsilon": ["Ghrl"],
    }
    # Leave out the review markers when constructing an illustrative expression graph.
    keep = ~a.var_names.isin(list(chain.from_iterable(markers.values())))
    z = TruncatedSVD(n_components=24, random_state=12).fit_transform(a.layers["lognorm"][:, keep])
    graph = kneighbors_graph(z, n_neighbors=15, include_self=False)
    a.obsp["connectivities"] = graph.maximum(graph.T)
    # Neighbor votes illustrate the review interface. They are not model validation.
    votes = pd.get_dummies(a.obs[group], dtype=float)
    a.obsm["votes"] = pd.DataFrame(
        graph @ votes.to_numpy() / 15, index=a.obs_names, columns=votes.columns
    )
    review = cs.tl.annotation_review(
        a, key="votes", markers=markers, groupby=group, layer="lognorm"
    )
    review.to_csv(out / "review.csv")
    opts = {"outdir": out, "dpi": 155}
    cs.pl.annotation_review(a, review, filename="review", **opts)
    stats, groups = cs.tl.resolution_stability(
        a, resolutions=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2], repeats=5, random_state=11
    )
    stats.to_csv(out / "stability.csv", index=False)
    groups.to_csv(out / "partitions.csv")
    cs.pl.resolution_stability(stats, filename="stability", **opts)
    # Illustrative graph absorption only. A symmetric graph has no biological time direction.
    states = ["Alpha", "Beta", "Delta", "Epsilon"]
    p = cs.tl.fate_probabilities(a, terminal_key=group, terminal_states=states)
    p.join(a.obs[["fate_entropy", "fate_unresolved"]]).to_csv(out / "absorption.csv")
    cs.pl.fate_map(a, states=states, filename="absorption", **opts)
    plt.close("all")


def simulated(out):
    sim = demo_data()
    trends = cs.tl.dynamic_features(
        sim, [f"G{i}" for i in range(13, 25)], branch="lineage", pseudotime="pseudotime", bins=16
    )
    modules = cs.tl.trajectory_modules(trends, branch="A")
    modules.to_csv(out / "modules.csv", index=False)
    cs.pl.trajectory_modules(trends, modules, filename="modules", outdir=out, dpi=155)
    # Compare two existing views of one dataset, with all donors in each condition.
    sim.obsm["expression"] = TruncatedSVD(10, random_state=4).fit_transform(sim.X)
    metrics = cs.tl.integration_metrics(
        sim,
        batch_key="donor_id",
        label_key="cell_type",
        representations=["expression", "X_umap"],
        condition_key="condition",
    )
    metrics.to_csv(out / "mixing.csv", index=False)
    cs.pl.integration_metrics(metrics, filename="mixing", outdir=out, dpi=155)
    results, _, _ = cs.tl.pseudobulk_de(
        sim,
        design="~ donor_id + condition",
        contrast=("condition", "Post", "Pre"),
        metadata_cols=["donor_id"],
        min_cells=15,
    )
    patterns = cs.tl.effect_patterns(results)
    patterns.to_csv(out / "effects.csv", index=False)
    cs.pl.effect_dotplot(patterns, top_n=12, filename="effects", outdir=out, dpi=155)
    plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scp", type=Path, required=True)
    parser.add_argument("--paired-de", action="store_true")
    parser.add_argument("--outdir", type=Path, default=Path("review"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    pancreas(args.scp, args.outdir)
    if args.paired_de:
        simulated(args.outdir)
