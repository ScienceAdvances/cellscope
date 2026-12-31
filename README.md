[![Version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FScienceAdvances%2Fcellscope%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=blue)](https://github.com/ScienceAdvances/cellscope/blob/main/pyproject.toml) [![PyPI](https://img.shields.io/pypi/v/cellscope)](https://pypi.org/project/cellscope/) [![Downloads](https://img.shields.io/pepy/dt/cellscope?logo=pypi&label=downloads)](https://pepy.tech/projects/cellscope) [![License](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FScienceAdvances%2Fcellscope%2Fmain%2Fpyproject.toml&query=%24.project.license&label=license&color=%23bd0000)](https://github.com/ScienceAdvances/cellscope/blob/main/LICENSE) [![Stars](https://img.shields.io/github/stars/ScienceAdvances/cellscope?style=flat&logo=GitHub&color=yellow)](https://github.com/ScienceAdvances/cellscope) [![Docs](https://img.shields.io/badge/docs-GitHub-007ec6?logo=readthedocs)](https://github.com/ScienceAdvances/cellscope/tree/main/docs)

# ![CellScope — Single-cell transcriptomics in Python](docs/images/readme/banner.png)

Analyze single-cell RNA data in Python with AnnData or MuData. Start with counts,
map cell states, then compare cell proportions and gene expression across samples.

[Quick start](#quick-start) · [Paired samples](#paired-samples) · [Pancreatic cells](#pancreatic-cells) · [Analysis review](#analysis-review) · [Guides](#guides)

[![Six paired donors across two simulated conditions. The panels show cell populations, T-cell fractions, G1 expression and marker genes.](docs/images/examples/overview.png)](examples/python_gallery.py)

*Six simulated donors, two observations per donor, 4,800 cells. The paired lines
connect samples from the same donor. [Recreate this figure](examples/python_gallery.py).*

## Quick start

CellScope supports Python 3.10 or newer. For this example, start in a fresh
Python 3.12 environment. The command installs Leiden clustering and the NumPy
and pandas versions used for the figures. The example uses built-in data
and runs without R or a data download.

```bash
git clone https://github.com/ScienceAdvances/cellscope.git
cd cellscope
python -m pip install -e ".[clustering]" "numpy==2.3.5" "pandas==2.3.3"
```

The first plot shows where **G1** is expressed across 480 simulated cells.
The second uses the raw counts to compare T-cell expression in the same two
donors before and after the simulated change.

```python
import matplotlib.pyplot as plt
import cellscope as cs

adata = cs.io.toy_rna(n_cells=480, seed=0)
cs.pp.qc(adata, min_genes=5)
cs.tl.workflow(adata, n_top_genes=30, n_pcs=10, random_state=0)

meta = dict(condition_col="condition", donor_col="donor_id")
samples = cs.tl.sample_expression(adata, ["G1"], **meta)
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
cs.pl.embedding(adata, color="G1", frameon=False, size=20, ax=left)
cs.pl.sample_plot(samples, group="T", value="cpm", order=["pre", "post"], ax=right, **meta)
fig.savefig("quickstart.png", dpi=160)
```

![G1 expression on a UMAP and paired T-cell pseudobulk counts per million](docs/images/examples/quickstart.png)

The UMAP uses normalized expression in `adata.X`. The paired plot uses
`adata.layers["counts"]` to calculate counts per million (CPM) per sample and
cell type. Each dot on the right represents one sample.

## Paired samples

The [gallery script](examples/python_gallery.py) generates the six-donor dataset
in the opening figure. Run the following examples from the repository root.
To use your own data, supply `sample_id`, `donor_id`, `condition` and `cell_type`
in `adata.obs`, normalized expression in `X` and raw counts in `layers["counts"]`.

### Compare markers across samples

Each column is a cell type in one sample. The strip above the matrix identifies
the condition. Read across a row to see how one gene varies across samples.

```python
import cellscope as cs
from examples.python_gallery import demo_data

data = demo_data()
markers = {"T": ["G1", "G2"], "B": ["G3", "G4"], "Mono": ["G5", "G6"]}
cs.pl.group_heatmap(data, markers, sample_col="sample_id", annotations=["condition"])
```

![Six marker genes across cell types and paired samples, with pre and post annotations](docs/images/examples/markers.png)

### Follow expression along two branches

The simulation supplies the pseudotime and branch labels. Each point is a bin
mean. The curves show an early peak for G14, a middle peak for G18 and a late
peak for G22.

```python
trends = cs.tl.dynamic_features(
    data, [f"G{i}" for i in range(13, 25)], pseudotime="pseudotime", branch="lineage"
)
cs.pl.dynamic_plot(trends, features=["G14", "G18", "G22"])
```

![Mean expression and fitted trends along simulated branches A and B](docs/images/examples/trends.png)

### Test expression and cell fractions separately

Install PyDESeq2 with `python -m pip install -e ".[differential]"`. Aggregate
counts by sample and cell type, then include the donor in the model to account
for pairing. Test the fraction of each cell type separately using paired donors.

```python
de, profiles, models = cs.tl.pseudobulk_de(
    data,
    design="~ donor_id + condition",
    contrast=("condition", "Post", "Pre"),
    metadata_cols=["donor_id"],
    min_cells=15,
)
meta = dict(condition_col="condition", donor_col="donor_id")
counts = cs.tl.cell_composition(data, groupby="cell_type", **meta)
tests = cs.tl.composition_test(counts, comparison="Post", reference="Pre", **meta)
```

![T-cell volcano and MA plots, gene effects across cell types and changes in cell fractions](docs/images/examples/paired_de.png)

In this simulation, **G1** has a T-cell log₂ fold change of about **+0.74**.
The lower-right panel asks a different question. It shows changes in cell
fractions in percentage points. No fraction passes a 5% false discovery rate.

Generate the complete set of plots and CSV tables with one command.

```bash
python examples/python_gallery.py gallery --paired-de
```

See the [multisample tutorial](docs/python_exploration.md) for input checks,
annotation confidence and integration diagnostics.

## Pancreatic cells

The [reference gallery](docs/reference_figures.md#regenerate-all-26-panels)
uses two different 1,000-cell examples distributed by
[SCP](https://github.com/zhanghao-njmu/SCP) and [scop](https://github.com/mengxu98/scop).
Follow its download instructions for `SCP.rda` and `scop-example.rda`.
The Python reader converts each dataset to AnnData.

The [CellScope banner](examples/readme_banner.py) uses the UMAP coordinates
of all 1,000 cells in `SCP.rda`. Colors distinguish eight annotated subtypes.
The contours trace the density of cells in the embedding. To redraw it, run
`python examples/readme_banner.py --scp SCP.rda` from the repository root.

### Switch axes without changing colors

```python
from pathlib import Path
import cellscope as cs
from examples.reference_gallery import GENES, read_example

pancreas = read_example(Path("SCP.rda"), "scp")
opts = dict(color="SubCellType", labels="number", palette="scop")
cs.pl.embedding(pancreas, frameon=True, **opts)
cs.pl.embedding(pancreas, frameon=False, **opts)
```

![The same pancreatic cells and colors with full coordinate axes and short corner arrows](docs/images/reference/embedding-axes.png)

Use `frameon=True` for full axes and `frameon=False` for lower-left arrows.
Adjust the arrows with `axis_length` and `axis_origin`. Set `palette` independently
or reuse a category-to-color mapping across subsets.

### Compare individual cells with group means

The violin plots show the distribution of G2M scores and log-normalized *Fev*
expression. The heatmaps compare 13 genes across two levels of annotation.
Each heatmap standardizes group means separately for each gene.

```python
cells = read_example(Path("scop-example.rda"), "scop")
cs.pl.feature_stat(
    cells, ["G2M_score", "Fev"], groupby="SubCellType", layer="lognorm",
    kind="violin", palette="scop",
)
cs.pl.group_heatmap(
    cells, GENES, groupby=["CellType", "SubCellType"], normalize=True, palette="scop"
)
```

| Distributions by subtype | Mean expression by cell type and subtype |
| --- | --- |
| ![Violin plots of G2M scores and Fev expression](docs/images/reference/scop-FeatureStatPlot-1.png) | ![Two annotated heatmaps with a shared gene order](docs/images/reference/scop-GroupHeatmap-1.png) |

[Browse all 26 panel recipes](examples/reference_gallery.py) · [Read the notes on normalization and sampling](docs/reference_figures.md)

## Analysis review

[Recreate the figures and CSV tables](docs/analysis_review.md) · [Python script](examples/analysis_review.py)

Which cells need another look? On 1,000 SCP pancreas cells, the left panel
flags disagreement between neighbor votes and marker expression. The right
panel shows the fraction of each original subtype assigned to each reviewed
label. The original labels stay intact.

![Marker conflicts and reviewed labels](docs/images/analysis/review.png)

In a separate simulation, genes peak at different points along a branch.
Group fitted curves by shape and inspect the individual genes behind each mean.

```python
trends = cs.tl.dynamic_features(
    data, [f"G{i}" for i in range(13, 25)], pseudotime="pseudotime", branch="lineage", bins=16
)
modules = cs.tl.trajectory_modules(trends, branch="A", n_modules=3)
cs.pl.trajectory_modules(trends, modules)
```

![Three fitted gene modules along a simulated branch](docs/images/analysis/modules.png)

The [analysis guide](docs/analysis_review.md) also covers Leiden stability,
batch mixing, terminal probabilities, gene and pathway effects, communication
across samples, regulon activity and differential abundance.

## Guides

| Namespace | Common tasks | Documentation |
| --- | --- | --- |
| `cs.io` | Read and export data | [Seurat v5 import](docs/seurat_import.md) · [Loupe export](docs/loupe_export.md) · [Python and R exchange](docs/python_r_workflows.md) |
| `cs.pp` | Check quality, filter cells and normalize counts | [Quality control](docs/python_qc.md) · [AnnData preprocessing](docs/adata_preprocessing.md) |
| `cs.tl` | Model expression, cell states and population changes | [Differential expression](docs/differential-expression.md) · [Enrichment and activity](docs/enrichment.md) · [PhenoTrack](docs/phenotrack.md) · [CNV](docs/cnv.md) |
| `cs.pl` | Draw and save figures | [Single-gene plots](docs/gene_detection.md) · [UMAP axes](docs/dimplot.md) · [PCA variance](docs/pca_variance_ratio.md) · [Figure export](docs/plotting_output.md) |

Plots return Matplotlib objects. Pass `show=True` to display a figure from a
script, or set `filename`, `outdir`, `formats` and `dpi` to save it.

### Optional dependencies and related packages

| Install extra | Adds |
| --- | --- |
| `clustering` | Leiden clustering |
| `differential`, `limma`, `edger` or `de` | PyDESeq2, pylimma, edgePython or all three [DE backends](examples/differential_expression.py) |
| `functional` or `enrichment` | Gene-set scores, ORA, GSEA and activity estimates through `bulkscope` |
| `integration` | scvi-tools models |
| `r` | Optional R bridge for workflows such as Seurat import |

For [enrichment](docs/enrichment.md), select a contrast from a stored results
table in `uns["cellscope"]` with `cs.tl.ora` or `cs.tl.gsea`. For bulk comparisons,
export one cell type at a time with `cs.io.to_bulkscope` and match sample IDs.
Use `immune` for VDJ and clone analysis. For spatial data, write an H5AD file
and load it with `spatialscope.external.from_cellscope`.

### Runtime and migration

Use [device selection](docs/device.md) to configure CPU or GPU execution and
[runtime feedback](docs/user_feedback.md) to control logging. The
[RNA method catalog](docs/rna_methods.md) lists optional backends.

If migrating older scripts, replace `preprocessing`, `tools` and `plotting` with
`pp`, `tl` and `pl`. Readers and datasets live under `cs.io`. Use `cs.pp.subset`
for cell selection and `cs.io.backend_status()` to check optional R support.

[Design notes](DESIGN.md) · [中文设计文档](DESIGN.zh-CN.md) · [License](LICENSE)
