"""mRNA-backed enrichment, scoring and activity bridges on cellscope tables."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

import cellscope as cs

matplotlib.use("Agg")


@pytest.fixture
def rna():
    data = cs.io.toy_rna(n_cells=60, n_genes=30, seed=1)
    cs.pp.normalize(data)
    genes = list(data.var_names)
    rows = []
    for index, gene in enumerate(genes):
        lfc = 2.0 if index < 5 else (-2.0 if index < 8 else 0.0)
        pvalue = 0.001 if index < 8 else 0.9
        rows.append(
            {
                "gene": gene,
                "group": "T",
                "comparison": "T",
                "reference": "rest",
                "log2FoldChange": lfc,
                "pvalue": pvalue,
                "padj": pvalue,
                "scores": lfc,
                "method": "wilcoxon",
                "unit": "cell",
            }
        )
    table = pd.DataFrame(rows)
    data.uns["cellscope"] = {
        "de": {
            "params": {"method": "wilcoxon", "unit": "cell"},
            "backend": "scanpy",
            "backend_version": "test",
            "schema_version": "1.0",
            "table": table,
        }
    }
    return data


@pytest.fixture
def gene_sets(rna):
    genes = list(rna.var_names)
    return {"up_mod": genes[:5], "down_mod": genes[5:8], "mixed": genes[:8]}


def test_ora_records_provenance_and_selects_directions(rna, gene_sets):
    table = cs.tl.ora(rna, gene_sets=gene_sets, key="de", resource_version="fixture-v1")
    assert {"Term", "Adjusted P-value", "Count", "GeneRatio"}.issubset(table.columns)
    assert table.iloc[0]["Term"] == "mixed"
    entry = rna.uns["cellscope"]["ora"]
    assert entry["backend"] == "bulkscope"
    assert entry["params"]["resource_version"] == "fixture-v1"
    assert entry["params"]["contrast"] == {
        "group": "T",
        "comparison": "T",
        "reference": "rest",
    }
    assert entry["params"]["unit"] == "cell"
    assert entry["params"]["n_up"] == 5
    assert entry["params"]["n_down"] == 3
    assert entry["params"]["background_size"] == 30
    assert table.shape == entry["table"].shape

    up = cs.tl.ora(
        rna,
        gene_sets=gene_sets,
        key="de",
        direction="up",
        resource_version="fixture-v1",
        key_added="ora_up",
    )
    assert set(up["Term"]).issubset({"up_mod", "mixed"})
    assert up.attrs["bulkscope"]["direction"] == "up"
    assert rna.uns["cellscope"]["ora_up"]["params"]["n_down"] == 3
    assert "down_mod" not in set(up["Term"])

    down = cs.tl.ora(
        rna,
        gene_sets=gene_sets,
        key="de",
        direction="down",
        alpha=0.01,
        resource_version="fixture-v1",
        key_added="ora_down",
    )
    assert set(down["Term"]) == {"down_mod", "mixed"}


def test_ora_contrast_selection_and_gene_mapping(rna, gene_sets):
    multi = rna.uns["cellscope"]["de"]["table"].copy()
    other = multi.copy()
    other["group"] = "B"
    other["comparison"] = "B"
    other["log2FoldChange"] = -other["log2FoldChange"]
    rna.uns["cellscope"]["de"]["table"] = pd.concat([multi, other], ignore_index=True)
    with pytest.raises(ValueError, match="multiple contrasts"):
        cs.tl.ora(rna, gene_sets=gene_sets, key="de", resource_version="fixture-v1")
    selected = cs.tl.ora(
        rna, gene_sets=gene_sets, key="de", group="B", resource_version="fixture-v1"
    )
    assert rna.uns["cellscope"]["ora"]["params"]["contrast"]["group"] == "B"
    assert selected.attrs["bulkscope"]["n_up"] == 3

    mapped = rna.copy()
    mapped.var["symbol"] = [f"S{i}" for i in range(mapped.n_vars)]
    mapped.uns["cellscope"] = {
        "mapped": {
            **rna.uns["cellscope"]["de"],
            "table": rna.uns["cellscope"]["de"]["table"].head(10).copy(),
        }
    }
    result = cs.tl.ora(
        mapped,
        gene_sets={"first": ["S0", "S1", "S2"], "rest": ["S3", "S4", "S5", "S6", "S7"]},
        key="mapped",
        gene_id_col="symbol",
        resource_version="fixture-v1",
    )
    assert set(result["Term"]) == {"first", "rest"}
    counts = dict(zip(result["Term"], result["Count"], strict=True))
    assert counts == {"first": 3, "rest": 5}
    assert rna.uns["cellscope"]["ora"]["params"]["gene_id_col"] is None

    no_p = rna.copy()
    base = rna.uns["cellscope"]["de"]["table"]
    base = base.loc[base["group"].astype(str).eq("T")]
    no_p.uns["cellscope"]["de"]["table"] = base.assign(padj=np.nan, pvalue=np.nan)
    with pytest.raises(ValueError, match="No tested genes with adjusted p-values"):
        cs.tl.ora(no_p, gene_sets=gene_sets, key="de", resource_version="fixture-v1")
    with pytest.raises(KeyError, match="not found"):
        cs.tl.ora(rna, gene_sets=gene_sets, key="missing", resource_version="fixture-v1")


def test_gsea_and_score_gene_sets(rna, gene_sets):
    table = cs.tl.gsea(
        rna,
        gene_sets=gene_sets,
        key="de",
        resource_version="fixture-v1",
        min_size=2,
        max_size=30,
    )
    assert {"Term", "NES", "FDR q-val"}.issubset(table.columns)
    entry = rna.uns["cellscope"]["gsea"]
    assert entry["params"]["score"] == "log2FoldChange"
    assert entry["params"]["contrast"]["group"] == "T"
    assert set(entry["profiles"]) == {f"set_{index}" for index in range(len(table))}
    assert all("running_score" in profile for profile in entry["profiles"].values())
    returned, profiles = cs.tl.gsea(
        rna,
        gene_sets=gene_sets,
        key="de",
        resource_version="fixture-v1",
        min_size=2,
        max_size=30,
        return_profiles=True,
        key_added="gsea_return",
    )
    assert profiles.keys() == rna.uns["cellscope"]["gsea_return"]["profiles"].keys()
    assert returned.shape == table.shape

    with pytest.raises(KeyError, match="score column"):
        cs.tl.gsea(
            rna,
            gene_sets=gene_sets,
            key="de",
            score="missing",
            resource_version="fixture-v1",
        )

    scores = cs.tl.score_gene_sets(
        rna,
        gene_sets,
        resource_version="fixture-v1",
        backend_options={"min_size": 2, "max_size": 100},
    )
    assert scores.shape == (rna.n_obs, 3)
    assert list(scores.columns) == ["down_mod", "mixed", "up_mod"]
    assert rna.obsm["score_ssgsea"].equals(scores)
    entry = rna.uns["cellscope"]["score_ssgsea"]
    assert entry["params"]["method"] == "ssgsea"
    assert entry["params"]["resource_version"] == "fixture-v1"
    assert entry["params"]["layer"] is None
    with pytest.raises(ValueError, match="Normalize expression"):
        cs.tl.score_gene_sets(rna, gene_sets, layer="counts", resource_version="fixture-v1")


def test_network_consensus_and_activity_tests(rna, monkeypatch, gene_sets):
    import bulkscope as mr

    calls = []

    def fake_network(name, **options):
        calls.append((name, options))
        frame = pd.DataFrame({"source": ["A"], "target": ["B"], "weight": [1.0]})
        frame.attrs["bulkscope"] = {"network": name, "resource_version": "fake"}
        return frame

    monkeypatch.setattr(mr.tl, "network", fake_network)
    frame = cs.tl.network("collectri", organism="mouse", use_cache=False)
    assert calls == [
        (
            "collectri",
            {
                "organism": "mouse",
                "resource_name": None,
                "resource_version": None,
                "use_cache": False,
            },
        )
    ]
    assert frame.attrs["bulkscope"]["resource_version"] == "fake"

    genes = list(rna.var_names)
    network = pd.DataFrame(
        {
            "source": ["TF1"] * 10 + ["TF2"] * 8,
            "target": genes[:10] + genes[10:18],
            "weight": 1.0,
        }
    )
    scores = cs.tl.consensus_activity(
        rna, network, methods=("ulm", "zscore"), resource_version="fixture"
    )
    assert scores.shape == (rna.n_obs, 2)
    assert list(scores.columns) == ["TF1", "TF2"]
    assert "activity_consensus_padj" in rna.obsm
    entry = rna.uns["cellscope"]["activity_consensus"]
    assert entry["backend"] == "decoupler"
    assert entry["params"]["methods"] == ["ulm", "zscore"]
    assert entry["params"]["resource_version"] == "fixture"
    with pytest.raises(ValueError, match="Normalize expression"):
        cs.tl.consensus_activity(rna, network, layer="counts", methods=("ulm", "zscore"))

    table = cs.tl.activity_de(rna, groupby="cell_type", activity_key="activity_consensus")
    assert set(table["feature"]) == {"TF1", "TF2"}
    assert {"group1", "group2", "p_value", "p_adj", "stars"}.issubset(table.columns)
    assert set(table["method"]) == {"wilcoxon"}
    entry = rna.uns["cellscope"]["activity_consensus_de"]
    assert entry["params"]["activity_key"] == "activity_consensus"
    assert entry["params"]["n_features"] == 2
    assert entry["table"].shape == table.shape


def test_plots_and_export(rna, gene_sets, tmp_path):
    cs.tl.ora(rna, gene_sets=gene_sets, key="de", resource_version="fixture-v1")
    cs.tl.gsea(
        rna,
        gene_sets=gene_sets,
        key="de",
        resource_version="fixture-v1",
        min_size=2,
        max_size=30,
    )
    genes = list(rna.var_names)
    network = pd.DataFrame(
        {
            "source": ["TF1"] * 10 + ["TF2"] * 8,
            "target": genes[:10] + genes[10:18],
            "weight": 1.0,
        }
    )
    cs.tl.consensus_activity(rna, network, methods=("ulm", "zscore"))

    dot = cs.pl.enrichment(rna, key="ora")
    assert len(dot.collections) == 1
    bar = cs.pl.enrichment(rna, key="ora", kind="bar")
    assert len(bar.patches) >= 2
    data_frame = rna.uns["cellscope"]["ora"]["table"].copy()
    data_frame.attrs["bulkscope"] = rna.uns["cellscope"]["ora"]["params"]
    assert cs.pl.enrichment(data_frame).collections
    with pytest.raises(KeyError, match="not found"):
        cs.pl.enrichment(rna, key="missing")

    gsea_table = rna.uns["cellscope"]["gsea"]["table"]
    dot_gsea = cs.pl.gsea_dotplot(rna, key="gsea")
    assert dot_gsea.collections
    assert cs.pl.enrichment(gsea_table).collections
    term = gsea_table.iloc[0]["Term"]
    running = cs.pl.gsea(rna, term=term, key="gsea")
    assert len(running.figure.axes) == 2
    ridge = cs.pl.gsea_ridge(rna, key="gsea", terms=[term])
    assert len(ridge.collections) == 1
    heat = cs.pl.activity_heatmap(rna, key="activity_consensus", groupby="cell_type")
    assert len(heat.images) == 1
    with pytest.raises(KeyError, match="obsm"):
        cs.pl.activity_heatmap(rna, key="missing")

    exported = cs.pl.enrichment(
        rna, key="ora", filename="enrichment", outdir=tmp_path, formats=("png",)
    )
    assert (tmp_path / "enrichment.png").read_bytes().startswith(b"\x89PNG")
    assert exported.figure is not None


def test_declares_bulkscope_dependency():
    from pathlib import Path

    config = pytest.importorskip("tomllib").loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text()
    )
    extras = config["project"]["optional-dependencies"]
    assert "bulkscope" in extras["enrichment"][0] or any(
        "bulkscope" in requirement for requirement in extras["enrichment"]
    )
    assert any("bulkscope" in requirement for requirement in extras["functional"])
