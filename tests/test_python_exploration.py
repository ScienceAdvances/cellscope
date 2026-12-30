"""End-to-end checks for Python-only summaries and plots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from mudata import MuData
from scipy import sparse

import cellscope as cs
from cellscope.pl._output import figures


@pytest.fixture
def data():
    a = cs.io.toy_rna(n_cells=120, n_genes=10)
    a.obsm["X_umap"] = np.random.default_rng(7).normal(size=(len(a), 2))
    a.obs["cell_type"] = pd.Categorical(a.obs.cell_type, categories=["T", "B"])
    a.obs["time"] = np.arange(len(a), dtype=float)
    yield a
    plt.close("all")


@pytest.mark.parametrize("dense", [False, True])
def test_absent_vs_zero_and_partial_coverage(dense):
    obs = pd.DataFrame(
        {
            "s": ["a", "a", "b", "b", "c", "d"],
            "g": ["T", "T", "T", "B", "B", "B"],
            "arm": ["before", "before", "after", "after", "before", "after"],
            "id": ["1", "1", "1", "1", "2", "2"],
        },
        index=list("abcdef"),
    )
    x = np.array([[2, 3, 5], [0, 10, 0], [0, 1, 0], [0, 0, 0], [1, 3, 0], [1, 1, 1]])
    a = AnnData(x if dense else sparse.csr_matrix(x), obs=obs)
    a.var_names = ["A", "B", "C"]
    table = cs.tl.sample_expression(
        a, ["A", "B"], sample_col="s", groupby="g", condition_col="arm", donor_col="id", layer=None
    )
    t = table.loc[table.gene.eq("A") & table.group.eq("T")].set_index("sample_id")
    assert t.at["a", "detection_pct"] == 50
    assert t.at["a", "cpm"] == 100000
    assert t.at["b", "cpm"] == 0
    assert np.isnan(t.at["c", "cpm"]) and t.at["c", "status"] == "absent"
    assert (
        table.loc[(table.sample_id == "b") & (table.group == "B"), "status"].eq("zero_depth").all()
    )
    axis = cs.pl.sample_plot(
        table, value="cpm", condition_col="arm", donor_col="id", group="T", gene="A"
    )
    assert "1 complete" in axis.get_title()
    assert axis.cellscope_table.displayed.sum() == 2
    assert len(axis.lines) == 1
    plt.close(axis.figure)
    heat = cs.pl.group_heatmap(a, ["A", "B"], sample_col="s", groupby="g", annotations="arm")
    assert np.isnan(heat.cellscope_means.loc["A", ("T", "d")])
    assert heat.cellscope_means.loc["A", ("T", "a")] == 1
    plt.close(heat.figure)


def test_summary_matches_existing_detection_and_mudata(data):
    table = cs.tl.sample_expression(MuData({"gex": data}), ["G1", "G2"], min_cells=11)
    assert set(table.status) == {"low_cells", "ok"}
    old = (
        cs.tl.gene_detection(data, "G1", min_cells=11)
        .set_index(["sample", "cell_type"])
        .sort_index()
    )
    new = table.query("gene=='G1' and status=='ok'").set_index(["sample_id", "group"]).sort_index()
    np.testing.assert_allclose(old[["detection_pct", "cpm"]], new[["detection_pct", "cpm"]])
    data.obs.loc[data.obs_names[0], "condition"] = "other"
    with pytest.raises(ValueError, match="constant"):
        cs.tl.sample_expression(data, "G1", condition_col="condition")


def test_paired_composition(data):
    t = cs.tl.cell_composition(
        data, groupby="cell_type", donor_col="donor_id", condition_col="condition"
    )
    axis = cs.pl.sample_plot(
        t, condition_col="condition", group="T", donor_col="donor_id", order=["pre", "post"]
    )
    assert len(axis.lines) == 2 and axis.cellscope_table.displayed.all()
    with pytest.raises(ValueError, match="donor"):
        cs.pl.sample_plot(t.assign(donor_id="d1"), condition_col="condition", donor_col="donor_id")
    with pytest.raises(ValueError, match="order"):
        cs.pl.sample_plot(t, condition_col="condition", order=["pre"])


def test_effects_do_not_pool_contrasts(data):
    t = pd.DataFrame(
        {
            "gene": ["a", "b", "c", "d"] * 2,
            "group": ["B"] * 4 + ["T"] * 4,
            "comparison": "post",
            "reference": "pre",
            "log2FoldChange": [2, 2, 1, -2, -2, 1, 1, 1],
            "padj": [0, 0.02, np.nan, np.nan, 0.01, 0.03, 0.9, np.nan],
        }
    )
    out = cs.tl.de_summary(t).set_index("gene")
    assert out.pattern.tolist() == ["opposite", "shared_direction", "no_hit", "untested"]
    axis = cs.pl.volcano(t, group="B", top_n=1)
    assert axis.cellscope_table.direction.tolist() == ["up", "up", "untested", "untested"]
    assert np.isfinite(axis.cellscope_table.display_y.iloc[0])
    assert t.padj.iloc[0] == 0 and len(axis.texts) == 1
    heat = cs.pl.effect_heatmap(t)
    assert np.isnan(heat.cellscope_table.at["c", "B"])
    with pytest.raises(ValueError, match="one group"):
        cs.pl.volcano(t)
    with pytest.raises(ValueError, match="comparison"):
        cs.tl.de_summary(pd.concat([t, t.assign(comparison="new")]))
    with pytest.raises(ValueError, match="unique"):
        cs.tl.de_summary(pd.concat([t, t]))


def test_confidence_and_missing_labels(data):
    data.obsm["p"] = np.tile([0.55, 0.45], (len(data), 1))
    with pytest.raises(ValueError, match="labels"):
        cs.tl.annotation_confidence(data, key="p")
    out = cs.tl.annotation_confidence(
        data, key="p", labels=["X", "Y"], groupby="cell_type", min_margin=0.2
    )
    assert out.uncertain.all() and out.agreement.eq(1).all()
    assert out.index.equals(data.obs_names)
    assert "uncertain" not in data.obs


def test_palette_facets_and_exports(data, tmp_path):
    assert len(set(cs.pl.palette(range(30)).values())) == 30
    assert cs.pl.palette(["a", "b"], "Paired")["a"] != cs.pl.palette(["a", "b"], "Paired")["b"]
    data.uns["cell_type_colors"] = ["red", "blue"]
    before = data.obsm["X_umap"].copy()
    cats = cs.pl.split_embedding(data, split_by="condition", labels=True, highlight="T")
    for axis in cats:
        np.testing.assert_allclose(axis.collections[1].get_facecolors()[0], [1, 0, 0, 1])
    panels = cs.pl.split_embedding(
        data,
        split_by="condition",
        features=["G1", "G2"],
        max_cells=10,
        filename="panels",
        formats=("pdf", "svg", "png"),
        outdir=tmp_path,
        dpi=85,
    )
    assert len(figures(panels)) == 1 and len(panels) == 4
    assert panels[0].cellscope_limits == panels[1].cellscope_limits
    assert panels[0].cellscope_cells.equals(panels[2].cellscope_cells)
    assert panels[0].get_xlim() == panels[1].get_xlim()
    np.testing.assert_array_equal(before, data.obsm["X_umap"])
    assert len(list(tmp_path.glob("panels.*"))) == 3


@pytest.mark.parametrize("kind", ["box", "violin", "stacked_violin", "ridge"])
def test_expression(data, kind):
    axes = cs.pl.feature_distribution(data, ["G1", "time"], kind=kind)
    assert len(axes) == 2
    with pytest.warns(UserWarning, match="Missing features"):
        axis = cs.pl.group_heatmap(
            data,
            {"first": ["G1", "bad"], "second": ["G1", "G2"]},
            sample_col="sample_id",
            annotations=["donor_id", "condition"],
        )
    assert axis.cellscope_missing == ["bad"]
    assert list(axis.cellscope_table.index) == ["G1", "G2"]
    assert axis.cellscope_counts.sum() == len(data)
    axis.figure.canvas.draw()


def test_report_uses_prefilter_events(data):
    filtered = cs.pp.filter_qc(
        data, batch_key="sample_id", method="fixed", min_counts=15, max_pct_mito=8, filter=True
    )
    axes = cs.pl.qc_report(filtered)
    summary = axes[0].cellscope_table
    assert summary.total.sum() == len(data)
    assert summary.kept.sum() == len(filtered)
    assert axes[2].cellscope_table.sum() == len(data) - len(filtered)


def test_dynamic_time_gaps(data):
    t = cs.tl.dynamic_features(data, ["time", "G1"], pseudotime="time", bins=12)
    assert t.loc[t.feature.eq("time"), "peak"].iloc[0] > 100
    assert len(cs.pl.dynamic_plot(t)) == 2
    assert cs.pl.dynamic_heatmap(t).cellscope_table.shape == (2, 12)
    data.obs["branch"] = np.where(data.obs.time.between(52, 59), "other", "main")
    gap = cs.tl.dynamic_features(data, "time", pseudotime="time", branch="branch", bins=12)
    assert np.isnan(gap.loc[gap.branch.eq("main"), "fitted"].iloc[5])
    with pytest.raises(ValueError, match="single branch"):
        cs.pl.dynamic_heatmap(gap)


def test_comparing_clusters_and_graphs(data):
    data.obsp["edges"] = sparse.eye(len(data), format="csr")
    out = cs.tl.integration_metrics(
        data,
        batch_key="sample_id",
        label_key="cell_type",
        representations="X_umap",
        graphs="edges",
        n_neighbors=3,
    )
    assert out.loc[out.representation.eq("edges"), "covered"].eq(0).all()
    assert out.loc[out.representation.eq("X_umap"), "covered"].sum() == len(data)
    assert data.obsp["edges"].nnz == len(data)
    ax = cs.pl.cluster_tree(data, ["cell_type", "cell_state", "sample_id"])
    assert ax.cellscope_table.n_cells.sum() == 2 * len(data)
    data.uns["paga"] = {
        "groups": "cell_type",
        "connectivities": sparse.csr_matrix([[0, 0.6], [0.6, 0]]),
    }
    assert len(cs.pl.paga(data).lines) == 1


def test_communication_distinct_pairs(data):
    t = pd.DataFrame(
        {
            "source": ["A", "A", "A"],
            "target": ["B", "C", "B"],
            "ligand_complex": ["a", "a", "b"],
            "receptor_complex": "c",
            "magnitude_rank": [0.05, 0.1, 0.01],
        }
    )
    assert cs.pl.communication(t, top_n=1).cellscope_table.ligand_complex.tolist() == ["b"]
    assert cs.pl.communication(t, kind="count").cellscope_table.at["A", "B"] == 2
    with pytest.raises(ValueError, match="one result"):
        cs.pl.communication(pd.concat([t, t]))


def test_composition_direction_and_ma(data):
    t = cs.tl.cell_composition(
        data, groupby="cell_type", condition_col="condition", donor_col="donor_id"
    )
    r = cs.tl.composition_test(
        t, condition_col="condition", donor_col="donor_id", comparison="post", reference="pre"
    )
    axis = cs.pl.composition_effects(r, comparison="post", reference="pre")
    assert len(axis.cellscope_table) == 2
    with pytest.raises(ValueError, match="comparison"):
        cs.pl.composition_effects(r, comparison="pre", reference="post")
    result = pd.DataFrame(
        {
            "baseMean": [0, 1, 100, 2],
            "log2FoldChange": [1, -2, 3, 6],
            "padj": [0.01, 0.6, 0.02, np.nan],
        }
    )
    ma = cs.pl.ma_plot(result)
    assert ma.get_xscale() == "log"
    assert ma.cellscope_table.displayed.tolist() == [False, True, True, False]
