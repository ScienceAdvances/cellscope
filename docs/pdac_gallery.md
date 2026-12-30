# PDAC real-data figure gallery (GSE155698)

This gallery exercises the Python-native single-cell summary and comparative
plots on a real pancreatic ductal adenocarcinoma (PDAC) dataset. Every figure
is shown as PNG below and is also written as vector PDF under
[`images/pdac/`](images/pdac/). The figures were generated with cellscope
1.3.1 from a cellscope-preprocessed h5ad of
[GSE155698](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE155698)
using the calls shown in each section.

## Dataset and labels

| Condition | Samples | Cells |
| --- | ---: | ---: |
| AdjacentNormal | 3 | 6,473 |
| HealthyPBMC | 4 | 10,660 |
| PDACPBMC | 17 | 48,940 |
| Tumor | 17 | 35,548 |
| **Total** | **41** | **101,621** |

The pre-filter object contained 102,862 cells; 101,621 cells and 25,234 genes
remain after QC. `X` is log-normalised, `layers["counts"]` holds raw counts,
`obsm` contains `X_pca`, `X_pca_harmony` and `X_umap`, and `obs["leiden"]`
holds the existing 25-cluster Leiden partition. `obs["group"]` stores the four
conditions above; it is copied to `obs["condition"]` because the long-form
composition outputs name their category column `group`.

For readable group plots, the 25 Leiden clusters were collapsed into 14 coarse
cell-type labels using canonical markers (`KRT19`/`KRT18`/`EPCAM` for Ductal,
`PRSS1`/`CPA1`/`CTRB1` for Acinar, `COL1A1`/`COL1A2`/`DCN` for Fibroblast,
and so on). These labels are a marker-based display annotation, not an
author-provided cell-type annotation.

| Coarse label | Leiden clusters | Coarse label | Leiden clusters |
| --- | --- | --- | --- |
| Ductal | 13, 20, 23 | B cell | 15 |
| Acinar | 4 | Plasma | 3, 19 |
| Fibroblast | 0, 14, 21 | Macrophage | 9 |
| Endothelial | 1 | Monocyte | 10 |
| T cell | 6, 7, 11, 24 | Neutrophil | 2, 16, 17, 18 |
| Cytotoxic T/NK | 5 | Mast | 12 |
| NK | 8 | Platelet | 22 |

Dense UMAP and feature-distribution panels use a 24,000-cell random subset
(`numpy.random.default_rng(42)`) so that the PDFs stay a manageable size;
sample-level summaries and pseudobulk differential expression use all
101,621 cells. All panels are exported with
`formats=("png", "pdf"), dpi=300`.

```python
import anndata as ad
import cellscope as cs

adata = ad.read_h5ad("06_clustered_rna.h5ad")
adata.obs["cell_type"] = adata.obs["leiden"].astype(str).map(CELLTYPE)
adata.obs["condition"] = adata.obs["group"].astype(str)
out = dict(outdir="figures/pdac", formats=("png", "pdf"), dpi=300)
```

## Quality control and dimensionality

`qc_report` plots the saved pre-filter event table in
`uns["filter_qc_all_cells"]`; the 41 samples were collapsed to the four
conditions there (`batch_key="group"`) so that all bars remain legible.

```python
adata.uns["filter_qc_all_cells"]["group"] = adata.uns["filter_qc_all_cells"]["Sample"].map(
    adata.obs[["sample_id", "condition"]].drop_duplicates().set_index("sample_id")["condition"]
)
cs.pl.qc_report(adata, batch_key="group", filename="pdac_qc_report", **out)
cs.pl.qc(adata, keys=["total_counts", "n_genes_by_counts", "pct_counts_mt"],
         groupby="condition", stripplot=False, inner="box",
         filename="pdac_qc_violin", **out)
cs.pl.pca_variance_ratio(adata, n_pcs=30, filename="pdac_pca_variance", **out)
```

![QC report across tissue groups](images/pdac/pdac_qc_report.png)

[PDF](images/pdac/pdac_qc_report.pdf)

![QC metric violins by condition](images/pdac/pdac_qc_violin.png)

[PDF](images/pdac/pdac_qc_violin.pdf)

![PCA variance ratio](images/pdac/pdac_pca_variance.png)

[PDF](images/pdac/pdac_pca_variance.pdf)

## Cell states on the UMAP

```python
cs.pl.embedding(sub, basis="umap", color="cell_type", frameon=False,
                legend_loc="right margin", legend_fontsize=8, size=6,
                filename="pdac_umap_cell_types", **out)
cs.pl.split_embedding(adata, groupby="cell_type", split_by="condition",
                      max_cells=6000, size=4,
                      filename="pdac_umap_split_group", **out)
cs.pl.split_embedding(sub, features=["KRT19", "PRSS1", "COL1A1", "CD3D"],
                      ncols=4, size=4, filename="pdac_umap_markers", **out)
```

The split panels show at most 6,000 cells per condition (titles report shown
vs total: AdjacentNormal 6,000/6,473, HealthyPBMC 6,000/10,660, PDACPBMC
6,000/48,940, Tumor 6,000/35,548).

![UMAP coloured by coarse cell type](images/pdac/pdac_umap_cell_types.png)

[PDF](images/pdac/pdac_umap_cell_types.pdf)

![UMAP split by condition](images/pdac/pdac_umap_split_group.png)

[PDF](images/pdac/pdac_umap_split_group.pdf)

![Marker expression on the UMAP](images/pdac/pdac_umap_markers.png)

[PDF](images/pdac/pdac_umap_markers.pdf)

## Marker expression across cell types

```python
cs.pl.dotplot(adata, marker_genes, groupby="cell_type",
              filename="pdac_dotplot", **out)
cs.pl.feature_distribution(adata, ["KRT19", "PRSS1", "COL1A1", "CD3D"],
                           groupby="condition", kind="violin", ncols=2,
                           filename="pdac_feature_distribution", **out)
cs.pl.group_heatmap(adata, MARKERS, groupby="cell_type",
                    filename="pdac_group_heatmap", **out)
```

`dotplot` uses the 34-gene marker panel (dot size: fraction expressing; colour:
mean expression per group). `feature_distribution` shows cell-level violins
per condition (descriptive, not a condition test). `group_heatmap` shows row
z-scores of the same lineage blocks across the 14 coarse cell types. Genes
absent from the matrix are skipped; Plasma uses `MZB1`/`DERL3`/`SSR4` and
Mast uses `TPSAB1`/`CPA3`/`KIT` for this reason.

![Marker dot plot](images/pdac/pdac_dotplot.png)

[PDF](images/pdac/pdac_dotplot.pdf)

![Feature distribution by condition](images/pdac/pdac_feature_distribution.png)

[PDF](images/pdac/pdac_feature_distribution.pdf)

![Marker block heat map](images/pdac/pdac_group_heatmap.png)

[PDF](images/pdac/pdac_group_heatmap.pdf)

## Sample-level composition

```python
counts = cs.tl.cell_composition(adata, groupby="cell_type", condition_col="condition")
tissue = counts[counts["condition"].isin(["AdjacentNormal", "Tumor"])].copy()

cs.pl.cell_ratio(adata, "condition", "cell_type", filename="pdac_cell_ratio", **out)
cs.pl.cell_composition(tissue, order=sample_order, legend=False, figsize=(11, 4))
cs.pl.sample_plot(tissue[tissue["group"].isin(["Ductal", "Acinar", "Fibroblast", "T cell"])],
                  condition_col="condition", order=["AdjacentNormal", "Tumor"], ncols=4,
                  filename="pdac_sample_plot_composition", **out)

tests = cs.tl.composition_test(tissue, condition_col="condition",
                               comparison="Tumor", reference="AdjacentNormal")
cs.pl.composition_effects(tests, comparison="Tumor", reference="AdjacentNormal",
                         filename="pdac_composition_effects", **out)
```

`cell_ratio` uses all cells; `cell_composition` and `sample_plot` show
per-sample fractions for the 20 tissue samples (the legend in
`pdac_cell_composition` was moved outside the axes in the gallery script).
`composition_test` is an unpaired Mann-Whitney comparison of sample fractions
(17 Tumor vs 3 AdjacentNormal). Acinar lost the most fraction (mean difference
-0.165, p = 0.018, FDR = 0.128); no category reached FDR < 0.05. Treat these
values as exploratory because the adjacent-normal group has only three
donors.

![Cell-type ratios by condition](images/pdac/pdac_cell_ratio.png)

[PDF](images/pdac/pdac_cell_ratio.pdf)

![Cell-type composition of tissue samples](images/pdac/pdac_cell_composition.png)

[PDF](images/pdac/pdac_cell_composition.pdf)

![Sample-level fractions for four cell types](images/pdac/pdac_sample_plot_composition.png)

[PDF](images/pdac/pdac_sample_plot_composition.pdf)

![Composition effect sizes](images/pdac/pdac_composition_effects.png)

[PDF](images/pdac/pdac_composition_effects.pdf)

## Sample-level expression

```python
samples = cs.tl.sample_expression(adata, ["KRT19", "MZB1", "COL1A1"],
                                  groupby="cell_type", condition_col="condition",
                                  min_cells=10)
cs.pl.sample_plot(samples_subset, condition_col="condition", value="cpm",
                  order=["AdjacentNormal", "Tumor"], ncols=3,
                  filename="pdac_sample_expression", **out)
```

Pseudobulk CPM for Ductal KRT19, Plasma MZB1 and Fibroblast COL1A1 across
tissue samples; each point is one sample and the bar is the median.
`min_cells=10` removes low-coverage samples, so titles report the sample
counts actually shown (Ductal 3 vs 16, Fibroblast 3 vs 13, Plasma 2 vs 11).

![Sample-level marker expression](images/pdac/pdac_sample_expression.png)

[PDF](images/pdac/pdac_sample_expression.pdf)

## Tumor vs adjacent normal pseudobulk DE

```python
cells = adata[adata.obs["condition"].isin(["Tumor", "AdjacentNormal"]) &
               adata.obs["cell_type"].ne("Platelet")].copy()
de, pdata, models = cs.tl.pseudobulk_de(
    cells, design="~ condition", contrast=("condition", "Tumor", "AdjacentNormal"),
    method="pydeseq2", sample_col="sample_id", groups_col="cell_type",
    layer="counts", min_cells=10, de_kwargs={"n_cpus": 32},
)
cs.pl.volcano(de, group="Ductal", top_n=8, min_effect=1,
              filename="pdac_de_volcano", **out)
cs.pl.ma_plot(de, group="Ductal", filename="pdac_de_ma", **out)
cs.pl.effect_heatmap(de, top_n=30, filename="pdac_de_effect_heatmap", **out)
```

Pseudobulk profiles were built per `sample_id` x `cell_type` (10 cells
minimum) from `layers["counts"]`; Platelet was excluded because no Tumor
sample had at least 10 platelets. Thirteen cell types were tested (185,340
gene-by-cell-type rows). Ductal has 123 genes with `padj < 0.05` and Fibroblast
has 1,746; the volcano and MA panels show Ductal, and the effect heat map
shows the top 30 genes across cell types (dots mark `padj <= 0.05`, grey genes
are untested after independent filtering). The adjacent-normal reference has
only 3 donors, so this is an exploratory contrast. MA major ticks were thinned
to powers of ten in the gallery script to avoid overlapping labels.

![Volcano plot for Ductal Tumor vs AdjacentNormal](images/pdac/pdac_de_volcano.png)

[PDF](images/pdac/pdac_de_volcano.pdf)

![MA plot for Ductal Tumor vs AdjacentNormal](images/pdac/pdac_de_ma.png)

[PDF](images/pdac/pdac_de_ma.pdf)

![DE effect heat map across cell types](images/pdac/pdac_de_effect_heatmap.png)

[PDF](images/pdac/pdac_de_effect_heatmap.pdf)

## PAGA connectivity

```python
import scanpy as sc
sc.tl.paga(adata, groups="cell_type")
cs.pl.paga(adata, threshold=0.05, filename="pdac_paga", **out)
```

PAGA connectivities were computed on the existing kNN graph with the 14
coarse cell-type groups and drawn over the UMAP coordinates.

![PAGA graph over UMAP](images/pdac/pdac_paga.png)

[PDF](images/pdac/pdac_paga.pdf)

## Cell-cell communication

Tumor cells were downsampled to 14,000 cells; 13 cell types with at least
100 Tumor cells were tested with LIANA 2.1.2 (`rank_aggregate`,
`resource_name="consensus"`, `expr_prop=0.1`, `n_perms=100`, `n_jobs=16`,
30,636 rows). The `count` view counts distinct ligand-receptor pairs in the
result table per sender-receiver pair. The `dot` view keeps the 15 highest
ranked interactions within a four-cell-type subset (Ductal, Fibroblast,
Macrophage, T cell), coloured by `magnitude_rank` (lower is stronger). Both
are exploratory because of the downsampling and reduced permutation count.

```python
cs.pl.communication(res, kind="count", filename="pdac_communication_count", **out)
sub = res[res["source"].isin(sel) & res["target"].isin(sel)]
cs.pl.communication(sub, top_n=15, filename="pdac_communication", **out)
```

![Communication pair counts](images/pdac/pdac_communication_count.png)

[PDF](images/pdac/pdac_communication_count.pdf)

![Top interactions among four cell types](images/pdac/pdac_communication.png)

[PDF](images/pdac/pdac_communication.pdf)
