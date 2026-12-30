[![Version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FScienceAdvances%2Fcellscope%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=blue)](https://github.com/ScienceAdvances/cellscope/blob/main/pyproject.toml) [![License](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FScienceAdvances%2Fcellscope%2Fmain%2Fpyproject.toml&query=%24.project.license&label=license&color=%23bd0000)](https://github.com/ScienceAdvances/cellscope/blob/main/LICENSE) [![Stars](https://img.shields.io/github/stars/ScienceAdvances/cellscope?style=flat&logo=GitHub&color=yellow)](https://github.com/ScienceAdvances/cellscope) [![PyPI](https://img.shields.io/pypi/v/cellscope)](https://pypi.org/project/cellscope/) [![PyPI Downloads](https://img.shields.io/pepy/dt/cellscope?logo=pypi)](https://pepy.tech/projects/cellscope) [![Docs](https://img.shields.io/badge/docs-GitHub-007ec6?logo=readthedocs)](https://github.com/ScienceAdvances/cellscope/tree/main/docs)

# cellscope

Single-cell transcriptome and cell-state analysis on AnnData and MuData.
The package contains RNA algorithms; other assay implementations are archived
outside this repository for separate packages.
Use cellscope for RNA workflows and immune for VDJ, clones, and joint
clone/state analysis. Both use native scverse data objects.

Spatial transcriptomics belongs to `spatialscope`, which follows the same
`io / pp / tl / pl` shape and AnnData contract but does not depend on cellscope.
Scanpy stays the RNA backend here; Squidpy-backed spatial graphs, spatial
autocorrelation, neighborhood/permutation tests and image features are
SpatialScope's optional `spatialscope[squidpy]` backends. To continue a cellscope
workflow with spatial analysis, write h5ad and call
`spatialscope.external.from_cellscope`; see spatialscope's ECOSYSTEM.md for the
dependency direction and expression-convention handoff.

```python
import cellscope as cs

adata = cs.io.toy_rna()
cs.pp.qc(adata, min_genes=5)
cs.tl.workflow(adata, n_top_genes=30, n_pcs=10)
cs.pl.embedding(adata, color="cell_type")
composition = cs.tl.cell_composition(adata, groupby="cell_type")
```

Install `cellscope[clustering]` for Leiden, `cellscope[functional]` for
decoupler scores, `cellscope[differential]` for sample-level count inference,
`cellscope[enrichment]` for bulkscope-backed ORA, GSEA, gene-set scoring and
activity consensus, and `cellscope[integration]` for optional scvi-tools models.
`functional` and `enrichment` install the sibling `bulkscope` package, which
requires Python 3.10 or newer.

## SCP and scop figures in Python

[Recreate 26 published panels](docs/reference_figures.md) with the original
example datasets, or apply their palettes, legends and layouts to your own
cells. The example below reuses the UMAP above and runs entirely in Python.

| SCP · Numbered clusters | scop · Group expression |
| --- | --- |
| [![Numbered UMAP](docs/images/reference/SCP-CellDimPlot-7.png)](docs/reference_figures.md) | [![Two group heatmaps](docs/images/reference/scop-GroupHeatmap-1.png)](docs/reference_figures.md) |

```python
cs.pl.embedding(adata, color="cell_type", labels="number", frameon=True)
cs.pl.embedding(adata, color="cell_type", labels="number", frameon=False)
cs.pl.feature_stat(adata, adata.var_names[:2].tolist(), groupby="cell_type",
                   kind="violin", palette="scop")
```

Use `frameon=True` for full axes or `frameon=False` for short arrows in the
lower left. [Compare both views](docs/reference_figures.md#embedding-axes)
and set `palette` independently.

## Python analysis and figure gallery

[Explore paired samples, annotation confidence, integration diagnostics and
trajectory trends](docs/python_exploration.md). The [reproducible gallery](examples/python_gallery.py)
uses simulated data, existing Python dependencies and no R runtime.

```python
meta = dict(condition_col="condition", donor_col="donor_id")
samples = cs.tl.sample_expression(adata, ["G1", "G2"], **meta)
cs.pl.sample_plot(samples, group="T", value="cpm", order=["pre", "post"], **meta)
cs.pl.split_embedding(adata, features=["G1", "G2"], split_by="condition")
```

### Real-data gallery

Figures made from GSE155698 (PDAC scRNA-seq, 41 samples, 101,621 cells) with
the plotting API above; see the [PDAC gallery guide](docs/pdac_gallery.md) for
all 20 figures (PNG and PDF), the marker-based cell-type map and the calls
used.

| Cell types on the UMAP | Marker dot plot |
| --- | --- |
| [![Cell types](docs/images/pdac/pdac_umap_cell_types.png)](docs/pdac_gallery.md) | [![Marker dot plot](docs/images/pdac/pdac_dotplot.png)](docs/pdac_gallery.md) |
| **Sample composition** | **Tumor vs adjacent normal DE** |
| [![Cell-type ratios](docs/images/pdac/pdac_cell_ratio.png)](docs/pdac_gallery.md) | [![Volcano plot](docs/images/pdac/pdac_de_volcano.png)](docs/pdac_gallery.md) |

## Enrichment and activity

Enrichment and combined decoupler activity are provided by the sibling `bulkscope`
package instead of a second implementation. `cs.tl.ora`, `cs.tl.gsea`, and
`cs.tl.score_gene_sets` operate on a cellscope result table stored in
`uns["cellscope"][key]`, select one contrast, and write result tables and
resolved resource provenance back under `uns["cellscope"]`.

```python
import cellscope as cs

cs.pp.normalize(adata)
results, models = cs.tl.differential_expression(
    pdata,
    design="~ donor_id + condition",
    contrast=("condition", "post", "pre"),
    groups_col="cell_type",
    key_added="de",
)
ora = cs.tl.ora(pdata, gene_sets="GO_Biological_Process_2023", key="de",
                group="T", gene_id_col="symbol")
gsea = cs.tl.gsea(pdata, gene_sets="KEGG_2021_Human", key="de",
                  group="T", gene_id_col="symbol", key_added="gsea")
cs.pl.enrichment(pdata, key="ora", kind="dot")
cs.pl.gsea_dotplot(pdata, key="gsea")
cs.pl.gsea_ridge(pdata, key="gsea")
```

`cs.tl.gsea` stores running-score profiles beside the table for
`cs.pl.gsea` (one term) and `cs.pl.gsea_ridge`. `cs.tl.activity_de` tests
activity features between groups using bulkscope's pairwise Wilcoxon/t-test
contract. `cs.tl.network` and `cs.tl.consensus_activity` expose decoupler
resources and multi-method consensus on normalized expression; results are
stored in `obsm` with provenance in `uns["cellscope"]`. Cell-level marker
p-values remain exploratory; prefer pseudobulk DE for condition inference. See
[the enrichment guide](docs/enrichment.md) for contrast selection, identifier
mapping, and plotting options.

## Public API

| Namespace | Responsibilities | Examples |
| --- | --- | --- |
| `cs.io` | Read, write, convert and extract data | `read_10x`, `toy_rna`, `de_df` |
| `cs.pp` | Filter cells and prepare expression matrices | `qc`, `subset`, `normalize` |
| `cs.tl` | Analyze expression, cell states and populations | `pca`, `leiden`, `infercnv` |
| `cs.pl` | Visualize results | `embedding`, `dotplot`, `volcano` |

### Migrating existing scripts

The four namespaces are importable packages. Replace direct imports of
`cellscope.preprocessing`, `cellscope.tools` and `cellscope.plotting` with
`cellscope.pp`, `cellscope.tl` and `cellscope.pl`, respectively.

- Use `cs.io` for functions previously under `cs.get` and `cs.datasets`,
  for `read_json`, and for R conversions and backend checks.
- Use `cs.pp.subset` for cell selection.
- Use `cs.io.configure_logging()` and `cs.io.device_info()` for runtime configuration
  and diagnostics. The `cs.settings` configuration object remains available.
- See the [RNA method guide](docs/rna_methods.md) for the former method catalog.
  The combined installation extra is now `cellscope[rna-methods]`.

## Analysis features

See [single-gene plots](docs/gene_detection.md) for separate cell type and expression maps, detection percentages and pseudobulk CPM intervals.

Clone phenotype tracking is available through `cs.tl.phenotrack`,
`cs.tl.phenotrack_aggregate`, `cs.pl.phenotrack`, and
`cs.pl.phenotrack_ternary`. These accept existing Scanpy state annotations
or state probabilities and supplied clone identities.
See [PhenoTrack](docs/phenotrack.md) for normalization, unbalanced flows,
equal-donor means, plotting and export.
Runtime feedback defaults to concise INFO: an ASCII startup logo, current
library and key results. DEBUG adds parameters, nested steps, backend epochs
and long-task heartbeats. WARNING shows only warnings; QUIET disables messages. Configure it with
`cs.settings.verbosity = "quiet"` or `cs.io.configure_logging(log_file="analysis.log")`.
Set `CELLSCOPE_BANNER=0` before import to hide only the logo. See the
[runtime feedback guide](docs/user_feedback.md) for levels, batch messages and logging.

Core RNA workflows support lazy CPU/GPU selection with
`cs.settings.device = "auto"` (default), `"cpu"`, or strict `"gpu"`.
Supported functions accept a per-call `device=` override. Auto mode checks the
required GPU stack per operation and reports CPU fallbacks; successful calls
record the backend in `adata.uns["cellscope"]["devices"]`.
See [device selection](docs/device.md) for supported functions, parameter
compatibility, legacy flags, and algorithms that retain their CPU interface.

See [DESIGN.md](DESIGN.md) for purpose, ownership, data conventions,
interfaces, statistical assumptions, dependencies, and extension plans.

The [Single-cell Best Practices guide](docs/rna_methods.md) maps tutorial
chapters to Python-first interfaces, focused optional dependencies and explicit
R backends. Use `cs.io.backend_status()` to check R availability.

Chinese version: [DESIGN.zh-CN.md](DESIGN.zh-CN.md).

Import Seurat v5 RDS objects directly into AnnData with
`cs.io.read_seurat_rds("sample.rds")`. The reader preserves RNA expression,
metadata, identities and embeddings, including split v5 layers. It requires
R with Seurat installed; see the [Seurat import guide](docs/seurat_import.md).

Use `cs.io.write_cloupe()` to export AnnData or MuData for 10x Loupe Browser.
See the [Loupe export guide](docs/loupe_export.md).

Cell-level `tl.find_markers` / `tl.find_all_markers` and sample-level
`tl.differential_expression` / `tl.pseudobulk_de` support explicit method
selection. Sample-level backends include PyDESeq2, pylimma (TMM/voom), and
edgePython (QL/LRT). Install `cellscope[de]` for all DE backends or select
`differential`, `limma`, or `edger`. See the
[differential analysis guide](docs/differential-expression.md) and
[executable example](examples/differential_expression.py).

Embedding plots with small lower-left axes: see [dimplot guide](docs/dimplot.md).

Numeric-axis PCA scree plots: see [PCA variance guide](docs/pca_variance_ratio.md).

Single-cell CNV analysis and saved outputs are described in the [CopyKAT and infercnvpy guide](docs/cnv.md).

All plotting functions share optional filename/outdir/formats/dpi export and native plot returns: [plot output guide](docs/plotting_output.md).

See [Python and independent R workflows](docs/python_r_workflows.md) for sparse exports, SCE/Seurat RDS, standalone R scripts and result import.

## Sample-level exchange

With decoupler and bulkscope installed, run
`pb = cs.tl.pseudobulk(data, metadata_cols=["donor_id", "condition"])`, then
`t = cs.io.to_bulkscope(pb, group="T", assay_id="T", feature_id_type="symbol")`.
Select one observed cell type per view. The output records aggregation settings
and count provenance in `t.uns["bulkscope"]`. Match to bulk profiles by sample ID.
