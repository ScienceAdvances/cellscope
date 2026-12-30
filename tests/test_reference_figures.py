"""Statistical and artist-level checks for reference-style figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from matplotlib.colors import to_hex
from mudata import MuData
from scipy import sparse

import cellscope as cs


@pytest.fixture
def cells():
    a = AnnData(
        sparse.csr_matrix([[1.0, 1, 0], [2, 8, 0], [0, 3, 0], [0, 0, 0], [3, 0, 1], [1, 2, 7]])
    )
    a.var_names = ["L", "R", "Other"]
    a.obs["lineage"] = pd.Categorical(list("AABBCC"), categories=["B", "A", "C", "unused"])
    a.obs["parent"] = ["P"] * 4 + ["Q"] * 2
    a.obs["phase"] = pd.Categorical(list("ggssgs"), categories=["g", "s"])
    a.obs["score"] = [-1.0, 0, 2, 1, 5, 3]
    a.layers["lognorm"] = a.X.log1p()
    a.obsm["X_umap"] = np.array([[0.0, 1], [1, 2], [2, 1], [2, 3], [3, 4], [4, 4]])
    yield a
    plt.close("all")


def test_palette_order(cells):
    assert list(cs.pl.palette(range(8), "scop").values()) == [
        "#1772B4",
        "#0AA344",
        "#F9BD10",
        "#F97D1C",
        "#ED5736",
        "#D70440",
        "#5976BA",
        "#8076A3",
    ]
    assert list(cs.pl.palette(range(8), "scp").values())[4:6] == ["#FDBF6F", "#FF7F00"]
    assert len(set(cs.pl.palette(range(31), "scop").values())) == 31
    ax = cs.pl.embedding(cells, color="lineage", style="scp", labels="number")
    assert [t.get_text() for t in ax.get_legend().texts] == ["1: B(2)", "2: A(2)", "3: C(2)"]
    assert to_hex(ax.collections[0].get_facecolors()[0]) == "#1f78b4"
    assert ax.texts[-1].get_text() == "nCells:6"
    assert ax.texts[0].get_position() == pytest.approx((2, 2))
    assert "lineage_colors" not in cells.uns


def test_numeric_cutoff_and_corner_axes(cells):
    original = cells.obsm["X_umap"].copy()
    a = cs.pl.cell_dim(cells, color="score")
    assert a.texts[-1].get_text() == "nPos:4, 66.7%"
    assert a.collections[1].get_clim() == pytest.approx([1, 4.94])
    np.testing.assert_allclose(a.collections[1].get_array(), [1, 2, 3, 5])
    assert len(a.child_axes) == 1
    b = cs.pl.cell_dim(cells, color="score", cutoff=-np.inf)
    assert b.texts[-1].get_text() == a.texts[-1].get_text()
    assert len(b.collections[1].get_array()) == 6
    c = cs.pl.cell_dim(cells, color="L", layer="lognorm", frameon=False)
    assert not c.axison
    assert [t.get_text() for t in c.texts[-2:]] == ["umap_1", "umap_2"]
    np.testing.assert_allclose(
        c.cellscope_table.value, cells.layers["lognorm"][:, 0].toarray().ravel()
    )
    np.testing.assert_array_equal(original, cells.obsm["X_umap"])


def test_composition_and_background(cells):
    ax = cs.pl.cell_stat(cells, groupby="lineage", stat="phase", style="scop")
    np.testing.assert_allclose(ax.cellscope_table, [[0, 1], [1, 0], [0.5, 0.5]])
    assert ax.get_ylabel() == "Percentage"
    assert len(ax.texts) == 4
    ax = cs.pl.cell_stat(cells, stat="phase", label=False, style="scop")
    np.testing.assert_allclose(ax.cellscope_counts, [[3, 3]])
    ax = cs.pl.cell_stat(cells, groupby="lineage", stat="phase", background="parent", kind="count")
    assert len(ax.containers) == 2 and ax.cellscope_counts.to_numpy().sum() == 6
    with pytest.raises(ValueError, match="background"):
        cs.pl.cell_stat(cells, groupby="parent", stat="phase", background="lineage")


@pytest.mark.parametrize("kind", ["violin", "box", "ridge", "dot"])
def test_feature_panels(cells, kind):
    axes = cs.pl.feature_distribution(
        cells, ["score", "L"], groupby="lineage", kind=kind, style="scop"
    )
    assert len(axes) == 2 and axes[0].figure is axes[1].figure
    assert axes[0].cellscope_table.at["B", "50%"] == 1.5
    assert axes[1].cellscope_table.at["A", "mean"] == 1.5
    if kind == "dot":
        assert axes[0].cellscope_bins.shape == (3, 14)
        np.testing.assert_array_equal(axes[0].cellscope_bins.sum(axis=1), [2, 2, 2])
    if kind == "ridge":
        assert len(axes[0].collections) == 3
    axes[0].figure.canvas.draw()


@pytest.mark.parametrize("dense", [False, True])
def test_multi_heatmap(cells, dense):
    if dense:
        cells.X = cells.X.toarray()
    axes = cs.pl.group_heatmap(
        cells, ["L", "R"], groupby=["lineage", "phase"], style="scp", normalize=True
    )
    np.testing.assert_allclose(axes[0].cellscope_means, [[0, 3500, 4250], [5000, 6500, 1000]])
    assert axes[0].images[0].get_clim() == (-1, 1)
    np.testing.assert_allclose(axes[0].images[0].get_array().std(axis=1, ddof=1), 1)
    assert len(axes[0].figure.axes) == 5
    assert axes[1].get_yticks().size == 0
    assert (
        cs.pl.group_heatmap(cells, ["L"], groupby="lineage", style="scop").cellscope_means.at[
            "L", "A"
        ]
        == 1.5
    )


def test_heatmap_sampling(cells):
    kwargs = {
        "features": ["L", "R"],
        "groupby": "lineage",
        "split_by": "phase",
        "max_cells": 1,
        "normalize": True,
    }
    a = cs.pl.feature_heatmap(cells, **kwargs)
    b = cs.pl.feature_heatmap(cells, **kwargs)
    assert a.cellscope_cells.equals(b.cellscope_cells)
    assert a.cellscope_table.shape == (2, 3)
    assert len(a.images) == 3 and len(a.patches) == 9
    assert a.cellscope_cells.is_unique
    assert len(cells) == 6


def test_similarity_and_correlations(cells):
    ax = cs.pl.cell_cor_heatmap(cells, groupby="lineage", features=["L", "R"])
    expected = 4.5 / np.hypot(1.5, 4.5)
    assert ax.cellscope_table.at["A", "B"] == pytest.approx(expected)
    np.testing.assert_allclose(np.diag(ax.cellscope_table), 1)
    axes = cs.pl.feature_cor(cells, ["L", "R", "score"], groupby="lineage")
    assert axes.shape == (3, 3)
    expected = np.corrcoef(cells.X.toarray()[:, :2].T)[0, 1]
    assert axes[0, 0].cellscope_table.at["L", "R"] == pytest.approx(expected)
    assert len(axes[1, 0].lines) == 1
    assert "r =" in axes[0, 1].texts[0].get_text()


def test_modality_and_exports(cells, tmp_path):
    data = MuData({"rna": cells})
    ax = cs.pl.cell_density(
        data,
        "score",
        groupby="phase",
        style="scp",
        mod="rna",
        outdir=tmp_path,
        filename="ridge",
        formats=("pdf", "png"),
    )
    assert ax.cellscope_table["count"].sum() == len(cells)
    assert all((tmp_path / ("ridge." + ext)).stat().st_size > 500 for ext in ("png", "pdf"))


def test_inputs(cells):
    with pytest.raises(ValueError, match="quantiles"):
        cs.pl.cell_dim(cells, color="L", quantiles=(0.9, 0.4))
    with pytest.raises(ValueError, match="style"):
        cs.pl.cell_stat(cells, stat="lineage", style="bad")
    with pytest.raises(ValueError, match="nonnegative"):
        cells.layers["bad"] = -cells.X
        cs.pl.feature_heatmap(cells, ["R"], groupby="phase", layer="bad", normalize=True)
    with pytest.raises(ValueError, match="variable"):
        cells.obs["constant"] = 0
        cs.pl.feature_cor(cells, ["constant", "L"], groupby="lineage")
