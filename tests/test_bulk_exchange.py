import numpy as np
import pytest

import cellscope as cs


def test_grouped_counts_and_provenance():
    pytest.importorskip("bulkscope")
    pytest.importorskip("decoupler")
    data = cs.io.toy_rna()
    cs.pp.normalize(data)
    data.uns["cellscope"]["read_cellbender"] = {"params": {"corrected_layer": "counts"}}
    pb = cs.tl.pseudobulk(data, min_cells=1)
    with pytest.raises(ValueError, match="Select one"):
        cs.io.to_bulkscope(pb, assay_id="all", feature_id_type="symbol")
    group = pb.obs["cell_type"].iloc[0]
    result = cs.io.to_bulkscope(pb, group=group, assay_id="sc", feature_id_type="symbol")
    assert result.uns["bulkscope"]["aggregation"]["count_source"] == "cellbender_corrected"
    mask = data.obs["cell_type"].eq(group).to_numpy()
    np.testing.assert_array_equal(
        result.X.sum(axis=0), np.asarray(data.layers["counts"][mask].sum(axis=0)).ravel()
    )
