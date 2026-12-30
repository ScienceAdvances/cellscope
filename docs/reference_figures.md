# Reproducing SCP and scop figures in Python

The [SCP gallery](https://zhanghao-njmu.github.io/SCP/reference/CellDimPlot.html)
and [scop gallery](https://mengxu98.github.io/scop/reference/FeatureStatPlot.html)
use different versions of a pancreatic cell dataset. CellScope renders these
panels from AnnData or a MuData modality using Matplotlib. No R runtime is needed.

| SCP · Pearson matrix | scop · Feature distributions |
| --- | --- |
| ![Six-gene correlations](images/reference/SCP-FeatureCorPlot-1.png) | ![G2M score and Fev distributions](images/reference/scop-FeatureStatPlot-1.png) |

## Embedding axes

![Full axes and short corner arrows on the same cells](images/reference/embedding-axes.png)

Use `frameon=True` for full axes with tick marks or `frameon=False` for short
arrows in the lower left. Both work with `embedding`, `dimplot`, `cell_dim`
and `split_embedding`. Neither setting changes coordinates or colors.
Use `axis_length` and `axis_origin` in panel fractions and override the axis
labels with `dim1label` and `dim2label`.

```python
import cellscope as cs

opts = dict(color="SubCellType", labels="number", palette="scop")
cs.pl.embedding(adata, frameon=True, **opts)
cs.pl.embedding(adata, frameon=False, **opts)
cs.pl.embedding(adata, frameon=False, axis_length=0.10, axis_origin=(0.06, 0.06), **opts)
```

| Function | When frameon is omitted | Default arrow length and origin |
| --- | --- | --- |
| `embedding` | Scanpy setting | 0.12 at (0.06, 0.06) |
| `dimplot` | Corner arrows | 0.12 at (0.06, 0.06) |
| `split_embedding` | Bare panels | 0.12 at (0.06, 0.06) |
| `cell_dim` | Full axes | 0.16 at (0, 0) |

Passing `labels`, `cutoff` or `quantiles` to `embedding` uses the single-field
`cell_dim` layout and its defaults. In that layout the full frame includes
counts and the compact layout omits them, following the published examples.
Older calls using `style` still select this layout. For ordinary Scanpy panels,
explicit `frameon=False` now draws arrows instead of leaving a bare panel.

## Use your own data

For this example, `adata` has UMAP coordinates in `obsm["X_umap"]`, counts in
`X`, log-normalized expression in `layers["lognorm"]`, and the indicated
annotation columns in `obs`. Substitute your own gene and column names.

```python
import cellscope as cs

cs.pl.embedding(adata, color="SubCellType", frameon=True, labels="number")
cs.pl.cell_dim(adata, color="G2M_score", frameon=False)
ax = cs.pl.cell_stat(adata, stat="Phase", groupby="SubCellType", palette="scop")
print(ax.cellscope_counts)

genes = ["Sox9", "Neurog3", "Hes6", "Fev"]
cs.pl.feature_stat(adata, ["G2M_score", "Fev"], kind="box",
                   layer="lognorm", groupby="SubCellType", palette="scop")
cs.pl.cell_density(adata, "Sox9", groupby="SubCellType")
cs.pl.group_heatmap(adata, genes, groupby=["CellType", "SubCellType"],
                    normalize=True)
cs.pl.feature_heatmap(adata, genes, groupby="CellType", split_by="Phase",
                      normalize=True, palette="scop", random_state=0)
cs.pl.cell_cor_heatmap(adata, features=genes, groupby="SubCellType", layer="lognorm")
cs.pl.feature_cor(adata, genes, groupby="SubCellType", layer="lognorm",
                  filename="correlations", outdir="figures")
```

- Use `palette="scp"` or `palette="scop"` to choose colors, or supply
  a mapping from `cs.pl.palette(categories, "scop")`. Other plots still
  support `style` for layout details such as box widths and ridge outlines.
  Categorical columns follow their declared order, with unused categories
  removed. Other columns use first occurrence. Beyond the 12 SCP or eight
  scop swatches, additional colors are generated.
- Figures return Matplotlib axes. Inspect `ax.cellscope_table` for the data
  or summary behind a panel. Multiple features or annotations can return
  multiple axes. Set `filename` to write PDF and PNG, or use `show=True`.

## Reading the panels

| Upstream examples | CellScope behavior |
| --- | --- |
| CellDimPlot, FeatureDimPlot | Use stored coordinates. Set `labels="name"` or `"number"` for categorical groups. Scores above zero are colored by default. Use `cutoff=-float("inf")` for the full range. The positive count still uses zero. |
| CellStatPlot | `kind="percent"` stacks fractions and `kind="count"` draws grouped counts. Use `background` for parent annotations. Empty segments have no label. |
| FeatureStatPlot, CellDensityPlot | `feature_stat` supports violin, box, dot and ridge panels. Dots summarize [14 intervals](https://github.com/mengxu98/scop/blob/main/R/ExpressionStatPlot.R) per variable feature. `cell_density` draws ridges. Gene values come directly from the selected layer. |
| GroupHeatmap | Pass a flat list of genes. Each annotation panel standardizes group means per gene with the sample standard deviation. `cellscope_means` holds the means before scaling. |
| FeatureHeatmap | Sample up to 100 cells per group by default, then split and standardize each gene across displayed cells. Inspect `cellscope_cells` for the chosen barcodes. |
| CellCorHeatmap | Compute cosine similarity between mean expression profiles for the selected genes. |
| FeatureCorPlot | Pearson coefficients above the diagonal, distributions on it and linear fits below it. Cell-level p-values are unadjusted and exploratory. They do not account for samples or donors. |

For both expression heatmaps, `normalize=True` scales each cell to 10,000
counts before averaging or standardization. Use it on counts only. Leave it
off for preprocessed expression. The default display clips z scores at ±1.

## Regenerate all 26 panels

From the checkout, install the two additional packages for reading serialized
examples and selecting highly variable genes. The plotting API uses the usual
CellScope dependencies.

```bash
python -m pip install -e . rdata==1.1.0 scikit-misc==0.5.3
curl -fL https://raw.githubusercontent.com/zhanghao-njmu/SCP/main/data/pancreas_sub.rda -o SCP.rda
curl -fL https://raw.githubusercontent.com/mengxu98/scop/main/data/pancreas_sub.rda -o scop-example.rda
MPLBACKEND=Agg python examples/reference_gallery.py --scp SCP.rda --scop scop-example.rda --outdir reference
```

The gallery writes 26 PNGs, 26 PDFs and ten CSVs with counts, means, marker
lists, correlations and similarities. The two upstream files may change.
Compare `git hash-object` for each input with the versions used here.

| Dataset | Git blob | Cells × genes | Positive G2M scores |
| --- | --- | --- | --- |
| [SCP](https://zhanghao-njmu.github.io/SCP/reference/pancreas_sub.html) | `69dd0d3eca5cabc3efc65158bb45a466623cab9c` | 1,000 × 15,958 | 122 |
| [scop](https://mengxu98.github.io/scop/reference/pancreas_sub.html) | `8a6e741d934cfb680cf17568b4829cb368cbc3ae` | 1,000 × 15,998 | 107 |

Only SCP contains the saved UMAP used in the comparison. The distribution
examples use raw counts for SCP and log1p of counts per 10,000 for scop.
The [SCP correlation example](https://zhanghao-njmu.github.io/SCP/reference/FeatureCorPlot.html)
uses log-normalized expression. Neurog3 and Hes6 give Pearson r = 0.577.

The individual-cell panels recompute markers in Python with a two-sided
Mann–Whitney test, a log2 fold-change threshold above 1, detection in at least
10% of either group and a Bonferroni-adjusted p-value below 0.05. Marker order
and sampled cells can differ. The [scop similarity panel](https://mengxu98.github.io/scop/reference/CellCorHeatmap.html)
uses 2,000 variable genes selected by Scanpy's seurat_v3 method. Differences
in feature selection, density smoothing, text placement and fonts remain.

For a visual audit, save the published example PNGs locally with the stems
listed in `examples/compare_figures.py`, such as `SCP-CellDimPlot-1.png`.
Run `python examples/compare_figures.py originals reference comparison.pdf`.
Only the comparison script needs the upstream images. Each page links to
its source. The package and gallery generator contain no reference images.
