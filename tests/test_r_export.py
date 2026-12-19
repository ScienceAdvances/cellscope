"""Real sparse Python/R roundtrips and strict ID alignment."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import mmread

import cellscope as cs


@pytest.fixture
def data():
    a = cs.io.toy_rna(n_cells=12, n_genes=6)
    a.obs["label"] = pd.Categorical(
        ["NA", None, "a"] * 4, categories=["a", "NA", "unused"], ordered=True
    )
    a.obs["flag"] = pd.array([True, None, False] * 4, dtype="boolean")
    a.obs["text"] = ["a\tb", 'x"z', None] * 4
    a.obsm["X_umap"] = np.arange(24).reshape(12, 2).astype(float)
    return a


def test_bundle(data, tmp_path):
    out = cs.io.export_r_bundle(data, tmp_path / "bundle")
    expected = data.layers["counts"].toarray().astype(float)
    np.testing.assert_array_equal(mmread(out / "counts.mtx").toarray(), expected.T)
    np.testing.assert_allclose(
        mmread(out / "logcounts.mtx").toarray(),
        np.log1p(expected / expected.sum(1)[:, None] * 1e4).T,
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["schema_version"] == 1
    assert manifest["reductions"] == {"X_umap": "reduction_0.tsv"}
    assert (out / "01_cellchat.R").is_file()
    np.testing.assert_array_equal(data.layers["counts"].toarray(), expected)
    with pytest.raises(FileExistsError):
        cs.io.export_r_bundle(data, out)
    data.layers["counts"][0, :] = 0
    with pytest.raises(ValueError, match="zero library"):
        cs.io.export_r_bundle(data, tmp_path / "empty")
    assert not (tmp_path / "empty").exists()


def test_sce_in_real_r(data, tmp_path):
    rscript = shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript unavailable")
    check = subprocess.run(
        [
            rscript,
            "-e",
            'quit(status=if(all(vapply(c("SingleCellExperiment","jsonlite"),requireNamespace,logical(1),quietly=TRUE))) 0 else 1)',
        ],
        capture_output=True,
        check=False,
    )
    if check.returncode:
        pytest.skip("R dependencies unavailable")
    out = cs.io.export_r_bundle(data, tmp_path / "bundle")
    script = tmp_path / "check.R"
    script.write_text("""
    args <- commandArgs(TRUE)
    source(file.path(args[1], "load_bundle.R"))
    sce <- load_bundle(args[1])
    stopifnot(identical(levels(sce$label), c("a", "NA", "unused")),
              is.ordered(sce$label), sum(is.na(sce$label)) == 4,
              is.logical(sce$flag), sum(is.na(sce$flag)) == 4,
              sce$text[1] == "a\\tb", is.na(sce$text[3]))
    Matrix::writeMM(SummarizedExperiment::assay(sce, "counts"), file.path(args[1], "back.mtx"))
    write.table(SingleCellExperiment::reducedDim(sce,"umap"),
                file.path(args[1],"back.tsv"), row.names=FALSE, col.names=FALSE, sep="\\t")
    """)
    subprocess.run([rscript, str(script), str(out)], check=True, capture_output=True)
    np.testing.assert_array_equal(
        mmread(out / "back.mtx").toarray(), data.layers["counts"].toarray().T
    )
    np.testing.assert_array_equal(np.loadtxt(out / "back.tsv"), data.obsm["X_umap"])


def test_r_results_alignment(data, tmp_path):
    ids = list(data.obs_names[::-1])
    path = tmp_path / "results.tsv"
    pd.DataFrame({"cell_id": ids, "pseudotime": range(12)}).to_csv(path, sep="\t", index=False)
    result = cs.io.read_r_results(data, path)
    assert result.index.equals(data.obs_names)
    assert result.iloc[0, 0] == 11
    assert "pseudotime" not in data.obs
    pd.DataFrame({"cell_id": ids[:3], "label": ["NA", "x", "y"]}).to_csv(
        path, sep="\t", index=False
    )
    with pytest.raises(ValueError, match="missing"):
        cs.io.read_r_results(data, path)
    result = cs.io.read_r_results(data, path, allow_partial=True)
    assert result.loc[ids[0], "label"] == "NA"
    pd.DataFrame({"cell_id": ["foreign"], "x": [1]}).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="unknown"):
        cs.io.read_r_results(data, path, allow_partial=True)


def test_packaged_templates_match_checkout():
    source = Path(__file__).parents[1]
    for template in (source / "cellscope/io/r_templates").glob("*.R"):
        assert template.read_bytes() == (source / "scripts/r" / template.name).read_bytes()


def test_embedded_sce_and_seurat(data, tmp_path):
    try:
        cs.io.require_packages(["SingleCellExperiment", "SeuratObject", "jsonlite"])
    except (ImportError, RuntimeError, OSError) as exc:
        pytest.skip(str(exc))
    from cellscope import _r

    sce_path = cs.io.write_sce(data, tmp_path / "sce.rds")
    seurat_path = cs.io.write_seurat(data, tmp_path / "seurat.rds")
    assert sce_path.stat().st_size > 0 and seurat_path.stat().st_size > 0
    sce = cs.io.to_sce(data)
    restored = cs.io.from_sce(sce)
    np.testing.assert_array_equal(
        restored.layers["counts"].toarray(), data.layers["counts"].toarray()
    )
    assert "logcounts" in restored.layers
    np.testing.assert_array_equal(restored.obsm["X_umap"], data.obsm["X_umap"])
    restored_seurat = cs.io.read_seurat_rds(seurat_path)
    np.testing.assert_array_equal(
        restored_seurat.layers["counts"].toarray(), data.layers["counts"].toarray()
    )
    np.testing.assert_allclose(
        restored_seurat.layers["data"].toarray(), restored.layers["logcounts"].toarray()
    )
    np.testing.assert_allclose(restored_seurat.obsm["X_umap"], data.obsm["X_umap"])
    assert _r._call(
        "function(path) methods::is(readRDS(path), 'Seurat')",
        packages=["SeuratObject"],
        path=str(seurat_path),
    )[0]
