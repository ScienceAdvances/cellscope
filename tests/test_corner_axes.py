"""Embedding corner axes stay within panels and never alter UMAP coordinates."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import cellscope as cs


@pytest.mark.parametrize("shift,scale", [(0, 1), (1000, 100), (-10000, 0.001)])
def test_dimplot_corner_axes_ignore_coordinate_range(tmp_path, shift, scale):
    data = cs.io.toy_rna(n_cells=60, n_genes=20)
    coordinates = np.random.default_rng(0).normal(size=(60, 2)) * scale + shift
    data.obsm["X_umap"] = coordinates.copy()
    ordinary = cs.pl.embedding(data, color="sample_id", frameon=False)
    expected_limits = ordinary.get_xlim(), ordinary.get_ylim()
    plt.close(ordinary.figure)
    axis = cs.pl.dimplot(
        data, reduction="umap", filename="corner", color="sample_id",
        formats=("png",), outdir=tmp_path, axis_length=0.1,
    )
    assert axis.axison is False
    arrows = [text for text in axis.texts if getattr(text, "arrow_patch", None) is not None]
    assert len(arrows) == 2
    assert all(text.xycoords == "axes fraction" for text in arrows)
    np.testing.assert_allclose((axis.get_xlim(), axis.get_ylim()), expected_limits)
    np.testing.assert_array_equal(data.obsm["X_umap"], coordinates)
    assert (tmp_path / "corner.png").stat().st_size > 0
    plt.close(axis.figure)


def test_multi_panel_corner_axes_and_normal_frame(tmp_path):
    data = cs.io.toy_rna(n_cells=60, n_genes=20)
    data.obsm["X_umap"] = np.random.default_rng(0).normal(size=(60, 2))
    axes = cs.pl.dimplot(data, "umap", "panels", color=["sample_id", "cell_type"],
                         formats=("png",), outdir=tmp_path)
    assert len(axes) == 2
    assert all(not axis.axison for axis in axes)
    assert axes[0].figure.get_size_inches()[0] > 7
    plt.close(axes[0].figure)
    axis = cs.pl.dimplot(data, "umap", "frame", color="sample_id", frameon=True,
                         formats=("png",), outdir=tmp_path)
    assert axis.axison
    assert not any(getattr(text, "arrow_patch", None) is not None for text in axis.texts)
    plt.close(axis.figure)


@pytest.fixture
def embedding_data():
    data = cs.io.toy_rna(n_cells=60, n_genes=20)
    data.obsm["X_umap"] = np.random.default_rng(7).normal(size=(60, 2))
    yield data
    plt.close("all")


def arrows_on(ax):
    return [t for t in ax.texts if getattr(t, "arrow_patch", None) is not None]


@pytest.mark.parametrize(
    "name, args",
    [
        ("dimplot", {"reduction": "umap", "color": "cell_type"}),
        ("embedding", {"color": "cell_type"}),
        ("embedding", {"color": "cell_type", "labels": "number"}),
        ("cell_dim", {"color": "cell_type"}),
        ("split_embedding", {"groupby": "cell_type"}),
    ],
)
def test_frameon_is_independent_of_palette(embedding_data, name, args):
    data = embedding_data
    coords = data.obsm["X_umap"].copy()
    plot = getattr(cs.pl, name)
    opts = dict(args, dim1label="Left", dim2label="Up", palette="scop")
    large = plot(data, frameon=True, **opts)
    small = plot(data, frameon=False, axis_length=0.18, axis_origin=(0.07, 0.1), **opts)
    assert large.axison and not arrows_on(large)
    assert len(large.get_xticks()) and len(large.get_yticks())
    assert (large.get_xlabel(), large.get_ylabel()) == ("Left", "Up")
    assert not small.axison
    arrows = arrows_on(small)
    assert len(arrows) == 2
    for arrow, tip in zip(arrows, [(0.25, 0.1), (0.07, 0.28)]):
        assert arrow.xycoords == "axes fraction"
        assert arrow.xy == pytest.approx(tip)
        assert arrow.xyann == pytest.approx((0.07, 0.1))
    assert [t.get_text() for t in small.texts[-2:]] == ["Left", "Up"]
    np.testing.assert_allclose(
        large.collections[0].get_facecolors(), small.collections[0].get_facecolors()
    )
    np.testing.assert_allclose(large.get_xlim(), small.get_xlim())
    np.testing.assert_allclose(large.get_ylim(), small.get_ylim())
    np.testing.assert_array_equal(data.obsm["X_umap"], coords)
    with pytest.raises(ValueError, match="axis_origin"):
        plot(data, **opts, frameon=False, axis_length=0.3, axis_origin=(0.8, 0.05))


def test_embedding_uses_arrow_axes_only_on_data_panels(embedding_data):
    fig = cs.pl.embedding(embedding_data, color=["cell_type", "G1"], frameon=False, return_fig=True)
    assert [len(arrows_on(ax)) for ax in fig.axes] == [2, 2, 0]
    panels = cs.pl.split_embedding(embedding_data, split_by="sample_id", frameon=False)
    assert len(panels) > 1 and all(len(arrows_on(ax)) == 2 for ax in panels)
    bare = cs.pl.split_embedding(embedding_data)
    assert not bare.axison and not arrows_on(bare)


def test_annotated_embeddings_without_style(embedding_data):
    data = embedding_data
    old = cs.pl.embedding(data, color="cell_type", style="scop", labels="name")
    new = cs.pl.embedding(data, color="cell_type", palette="scop", labels="name", frameon=True)
    np.testing.assert_allclose(
        old.collections[0].get_facecolors(), new.collections[0].get_facecolors()
    )
    assert old.cellscope_table.equals(new.cellscope_table)
    fig = cs.pl.embedding(data, color="G1", cutoff=0, frameon=False, return_fig=True)
    panel = fig.axes[0]
    assert len(arrows_on(panel)) == 2
    assert len(panel.child_axes) == 1 and not arrows_on(panel.child_axes[0])
