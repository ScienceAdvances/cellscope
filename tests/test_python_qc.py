"""Protect CellBender count provenance and barcode/feature alignment."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

import cellscope as cs


def test_cellbender_reader_aligns_barcodes_and_stable_gene_ids(monkeypatch, tmp_path):
    downstream = pytest.importorskip("cellbender.remove_background.downstream")
    import h5py
    import scanpy as sc

    raw = AnnData(sparse.csr_matrix([[10, 20, 30], [40, 50, 60], [1, 1, 1]]),
                  obs=pd.DataFrame(index=["a", "b", "empty"]),
                  var=pd.DataFrame({"gene_ids": ["id1", "id2", "id3"]},
                                   index=["one", "two", "three"]))
    corrected = AnnData(sparse.csr_matrix([[54, 36, 45], [27, 9, 18], [0, 0, 0]]),
                        obs=pd.DataFrame({"cell_probability": [0.9, 0.99, 0.1]},
                                         index=["b", "a", "empty"]),
                        var=pd.DataFrame({"gene_id": ["id3", "id1", "id2"]},
                                         index=["duplicate", "duplicate", "other"]))
    monkeypatch.setattr(downstream, "anndata_from_h5", lambda *a, **k: corrected.copy())
    monkeypatch.setattr(sc, "read_10x_h5", lambda *a, **k: raw.copy())
    output = tmp_path / "out.h5"
    with h5py.File(output, "w") as handle:
        handle.create_dataset("matrix/features/id", data=np.array(["id3", "id1", "id2"], dtype="S"))
    result = cs.io.read_cellbender(output, raw_file="raw.h5", library_id="lib")
    assert result.obs_names.tolist() == ["lib:b", "lib:a"]
    assert result.obs.barcode.tolist() == ["b", "a"]
    np.testing.assert_array_equal(result.layers["raw_counts"].toarray(), [[60, 40, 50], [30, 10, 20]])
    np.testing.assert_array_equal(result.layers["counts"].toarray(), [[54, 36, 45], [27, 9, 18]])
    assert result.var_names.is_unique
    result.write_h5ad(tmp_path / "corrected.h5ad")
