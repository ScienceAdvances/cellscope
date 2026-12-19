import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

import cellscope as cs


@pytest.fixture
def adata():
    a = AnnData(
        np.zeros((7, 2)),
        obs=pd.DataFrame(
            {
                "Sample": ["s1", "s1", "s2", "s2", "s1", "s1", "s2"],
                "CellType": pd.Categorical(["T"] * 4 + ["B"] * 3, categories=["T", "B", "unused"]),
            },
            index=list("abcdefg"),
        ),
    )
    a.var_names = ["G", "Other"]
    a.layers["counts"] = sparse.csr_matrix(
        [[0, 4], [2, 4], [1, 1], [3, 15], [0, 3], [0, 4], [3, 1]]
    )
    a.obsm["X_umap"] = np.arange(14).reshape(7, 2)
    a.uns["CellType_colors"] = ["blue", "orange", "red"]
    return a


KEYS = {"groupby": "CellType", "sample_col": "Sample"}


def test_sample_intervals(adata, tmp_path):
    opts = dict(**KEYS, min_cells=2)
    table = cs.tl.gene_detection(adata, "G", **opts)
    assert len(table) == 3
    np.testing.assert_allclose(table.cpm, [200000, 200000, 0])
    np.testing.assert_allclose(table.detection_pct, [50, 100, 0])
    d = cs.pl.gene_detection(adata, "G", filename="detection", outdir=tmp_path, **opts)
    b = cs.pl.gene_abundance(adata, "G", **opts)
    try:
        assert d.figure is not b.figure
        assert list(d.cellscope_table.index) == list(b.cellscope_table.index) == ["T", "B"]
        np.testing.assert_allclose(d.cellscope_table.loc["T"], [62.5, 75, 87.5, 2])
        assert b.cellscope_table.loc["B", "n_samples"] == 1
        assert b.cellscope_table.loc["T", "median"] == 200000
        pd.testing.assert_frame_equal(d.cellscope_samples, table)
        for ext in ("pdf", "png"):
            assert (tmp_path / f"detection.{ext}").stat().st_size > 0
    finally:
        plt.close(d.figure)
        plt.close(b.figure)


def test_same_coordinates(adata):
    opts = dict(**KEYS, max_cells=1, random_state=4)
    a = cs.pl.celltype_embedding(adata, **opts)
    g = cs.pl.gene_embedding(adata, "G", **opts)
    try:

        def points(ax):
            ax.figure.canvas.draw()
            return sorted(tuple(row) for coll in ax.collections for row in coll.get_offsets())

        assert len(points(a)) == 4
        assert points(a) == points(g)
        np.testing.assert_allclose(a.get_xlim(), g.get_xlim())
        np.testing.assert_allclose(a.get_ylim(), g.get_ylim())
        assert not adata.X.any()
    finally:
        plt.close(a.figure)
        plt.close(g.figure)


def test_dense_zero_gene(adata):
    adata.X[:, 1] = 2
    opts = dict(**KEYS, layer=None)
    b = cs.pl.gene_embedding(adata, "G", **opts)
    assert len(b.collections) == 1
    plt.close(b.figure)
    table = cs.tl.gene_detection(adata, "G", min_cells=1, **opts)
    assert (table.cpm == 0).all()
    adata.X[0, 0] = 0.5
    with pytest.raises(ValueError, match="integer"):
        cs.tl.gene_detection(adata, "G", **opts)


def test_validation(adata):
    with pytest.raises(KeyError, match="var_names"):
        cs.pl.gene_embedding(adata, "missing", **KEYS)
    with pytest.raises(ValueError, match="min_cells"):
        cs.pl.gene_detection(adata, "G", **KEYS)
    with pytest.raises(ValueError, match="max_cells"):
        cs.pl.celltype_embedding(adata, max_cells=0, **KEYS)
