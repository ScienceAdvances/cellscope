"""Protect the CNV checkpoint and figure export contract."""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData, read_h5ad
from scipy import sparse

import cellscope as cs
from cellscope.tl import _cnv


@pytest.mark.parametrize("fail_plot", [False, True])
def test_infercnv_checkpoints_before_plot(monkeypatch, tmp_path, fail_plot):
    adata = AnnData(
        np.ones((4, 3)),
        obs=pd.DataFrame({"type": ["ref", "tumor"] * 2}, index=list("abcd")),
        var=pd.DataFrame({"chromosome": ["chr1", "chr1", "chr2"], "start": [1, 2, 1],
                          "end": [2, 3, 2]}, index=list("xyz")),
    )
    matrix = sparse.csr_matrix([[0, 2], [-2, 0], [1, -2], [0, 0]])

    def infer(data, **kwargs):
        assert kwargs["reference_cat"] == ["ref"]
        data.obsm["X_cnv"] = matrix
        data.uns["cnv"] = {"chr_pos": {"chr1": 0, "chr2": 1}}

    def plot(data, **kwargs):
        assert (tmp_path / "result.h5ad").is_file()
        assert data.obs["type"].tolist() == ["ref", "tumor"] * 2
        if fail_plot:
            raise RuntimeError("plot failed")
        _, ax = plt.subplots()
        ax.imshow(data.obsm["X_cnv"].toarray())
        return {"heatmap_ax": ax}

    backend = SimpleNamespace(tl=SimpleNamespace(infercnv=infer),
                              pl=SimpleNamespace(chromosome_heatmap=plot))
    monkeypatch.setattr(_cnv, "dependency", lambda *_: backend)
    monkeypatch.setattr(_cnv, "version", lambda _: "0.6.1")
    options = dict(output_dir=tmp_path, reference_key="type", reference_cat="ref", groupby="type")
    if fail_plot:
        with pytest.raises(RuntimeError, match="plot failed"):
            cs.tl.infercnv(adata, **options)
    else:
        assert cs.tl.infercnv(adata, **options) is adata
        assert (tmp_path / "chromosome_heatmap.pdf").stat().st_size > 0
        assert (tmp_path / "chromosome_heatmap.png").stat().st_size > 0
    saved = read_h5ad(tmp_path / "result.h5ad")
    assert (saved.obsm["X_cnv"] != matrix).nnz == 0
    np.testing.assert_allclose(saved.obs["cnv_burden"], [1, 1, 1.5, 0])
    assert pd.read_csv(tmp_path / "cells.tsv", sep="\t")["barcode"].tolist() == list("abcd")
