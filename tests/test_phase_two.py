"""Numerical and rendering contracts for existing single-cell results."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData, read_h5ad
from scipy import sparse

import cellscope as cs


@pytest.fixture
def cells():
    a = AnnData(sparse.csr_matrix([[5, 0], [4, 0], [0, 4], [0, 4], [5, 0], [0, 1]]))
    a.var_names = ["G", "H"]
    a.obs["state"] = list("AABB??")
    a.obs["sample"] = list("ssstts")
    a.obsm["scores"] = pd.DataFrame(
        [[0.9, 0.1], [0.51, 0.49], [0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0, 1]],
        columns=["A", "B"],
        index=a.obs_names,
    )
    a.obsm["X_umap"] = np.arange(12).reshape(6, 2)
    a.obsp["connectivities"] = sparse.csr_matrix(
        (np.ones(6), ([4, 4, 4, 5, 5, 0], [0, 1, 2, 3, 4, 5])), shape=(6, 6)
    )
    yield a
    plt.close("all")


def test_review(cells, tmp_path):
    review = cs.tl.annotation_review(
        cells, markers={"A": ["G"], "B": ["H"]}, groupby="state", key="scores"
    )
    assert review.conflict.tolist() == [False, False, True, False, False, False]
    assert review.review_label.tolist() == ["A", "Unknown", "Unknown", "B", "A", "B"]
    axes = cs.pl.annotation_review(
        cells, review.iloc[::-1], filename="review", outdir=tmp_path, formats=["png"]
    )
    assert (tmp_path / "review.png").stat().st_size > 0
    assert axes[0].cellscope_table.index.equals(cells.obs_names)
    with pytest.raises(KeyError):
        cs.tl.annotation_review(
            cells, markers={"A": ["G"], "B": ["missing"]}, groupby="state", key="scores"
        )


def test_fates(cells, tmp_path):
    before = cells.obsp["connectivities"].copy()
    f = cs.tl.fate_probabilities(cells, terminal_key="state", terminal_states=["A", "B"])
    np.testing.assert_allclose(f, [[1, 0], [1, 0], [0, 1], [0, 1], [2 / 3, 1 / 3], [1 / 3, 2 / 3]])
    assert (before != cells.obsp["connectivities"]).nnz == 0
    assert len(cs.pl.fate_map(cells)) == 2
    cells.write_h5ad(tmp_path / "cells.h5ad")
    np.testing.assert_allclose(read_h5ad(tmp_path / "cells.h5ad").obsm["fate"], f)


def test_unresolved(cells):
    cells.obs["state"] = ["A", "?", "?", "B", "?", "?"]
    cells.obs["time"] = [1, 0, 0, 1, 0, 0]
    f = cs.tl.fate_probabilities(
        cells, terminal_key="state", terminal_states=["A", "B"], pseudotime="time"
    )
    np.testing.assert_allclose(f.iloc[4], [1 / 3, 0])
    assert cells.obs.fate_unresolved.iloc[4] == pytest.approx(2 / 3)
    assert cells.obs.fate_unresolved.iloc[1] == 1


def test_cluster_review(cells):
    pytest.importorskip("leidenalg")
    for _ in range(2):
        stats, groups = cs.tl.resolution_stability(
            cells, resolutions=[0.5, 1.0], repeats=3, fraction=1
        )
        assert groups.shape == (6, 2)
        assert stats.n_pairs.tolist() == [3, 3]
    cs.pl.resolution_stability(stats).figure.canvas.draw()
    with pytest.warns(UserWarning, match="confounded"):
        stats = cs.tl.integration_metrics(
            cells,
            batch_key="sample",
            label_key="state",
            condition_key="sample",
            representations=["X_umap"],
            graphs=["connectivities"],
            n_neighbors=2,
        )
    assert stats.confounded.all()
    cs.pl.integration_metrics(stats)[0].figure.canvas.draw()


def test_trajectory_modules(cells):
    t = pd.DataFrame(
        {
            "feature": np.repeat(list("abcd"), 5),
            "branch": "x",
            "pseudotime": np.tile(np.arange(5), 4),
            "fitted": [1, 2, 3, 4, 5, 2, 4, 6, 8, 10, 6, 5, 4, 3, 2, 1, 2, 3, 4, np.nan],
        }
    )
    out = cs.tl.trajectory_modules(t, branch="x", n_modules=2).set_index("feature")
    assert out.module.to_dict() == {"a": "M2", "b": "M2", "c": "M1", "d": "Unassigned"}
    axes = cs.pl.trajectory_modules(t, out.reset_index())
    assert len(axes) == 2 and "d" not in axes[0].cellscope_table.index


def test_pathways(cells):
    t = pd.DataFrame(
        {
            "group": ["A", "B", "A"],
            "Term": ["P", "P", "Q"],
            "NES": [-2, 2, 1],
            "q": [0.01, 0.01, 0.8],
        }
    )
    out = cs.tl.effect_patterns(t, feature="Term", effect="NES", adjusted="q")
    assert out.shape[0] == 4 and out.tested.sum() == 3 and out.hit.sum() == 2
    assert set(out[out.feature == "P"].pattern) == {"opposite"}
    cs.pl.effect_dotplot(out).figure.canvas.draw()
    with pytest.raises(ValueError, match="comparison"):
        cs.tl.effect_patterns(
            t.assign(comparison=["one", "two", "one"]), feature="Term", effect="NES", adjusted="q"
        )


def test_communication_and_regulons(cells):
    t = pd.DataFrame(
        {
            "source": "A",
            "target": "B",
            "ligand_complex": "L",
            "receptor_complex": "R",
            "sample_id": ["s", "t", "u"],
            "magnitude_rank": [0.01, 0.2, np.nan],
        }
    )
    out = cs.tl.communication_recurrence(t, samples=["s", "t", "u", "v"])
    assert out.coverage.item() == out.recurrence.item() == 0.5
    cs.pl.interaction_network(out).figure.canvas.draw()
    with pytest.raises(ValueError):
        cs.tl.communication_recurrence(pd.concat([t, t]))
    cells.obs["all"] = "one"
    r = cs.tl.regulon_summary(cells, groupby="all", sample_key="sample", key="scores")
    assert r[r.regulon == "A"].mean_activity.iloc[0] == pytest.approx(
        ((0.9 + 0.51 + 0.9) / 4 + (0.2 + 0.7) / 2) / 2
    )


def test_abundance(cells):
    cells.var["SpatialFDR"] = [0.02, np.nan]
    cells.var["logFC"] = [1, -1]
    cells.varm["X_milo_graph"] = np.eye(2)
    m = cs.tl.milo_results(cells)
    assert m.significant.tolist() == [True, False]
    cs.pl.abundance(m).figure.canvas.draw()
    a = cs.tl.coda_results(
        pd.DataFrame({"Final Parameter": [0.0, 0.42]}, index=["A", "B"]),
        credible=pd.Series([True, False], index=["B", "A"]),
    )
    assert a.credible.tolist() == [False, True]
    cs.pl.abundance(a).figure.canvas.draw()


def test_sample_communication(cells, monkeypatch):
    from cellscope.tl import _communication

    def fit(part, *, groupby):
        assert part.obs["sample"].nunique() == 1 and groupby == "state"
        part.obs["changed"] = True
        result = pd.DataFrame(
            [["A", "B", "L", "R", 0.01]],
            columns=["source", "target", "ligand_complex", "receptor_complex", "magnitude_rank"],
        )
        return result if part.obs["sample"].iloc[0] == "s" else result.iloc[:0]

    monkeypatch.setattr(_communication, "communication", fit)
    rows = cs.tl.communication_by_sample(cells, groupby="state", sample_col="sample")
    summary = cs.tl.communication_recurrence(rows, sample_col="sample")
    assert summary.coverage.item() == 0.5 and summary.recurrence.item() == 1
    assert "changed" not in cells.obs


def test_close_resolutions(cells):
    pytest.importorskip("leidenalg")
    _, groups = cs.tl.resolution_stability(
        cells, resolutions=[0.5000001, 0.5000002], fraction=1, repeats=2
    )
    assert groups.columns.tolist() == ["leiden_0.5000001", "leiden_0.5000002"]
