# Enrichment, gene-set scoring, and activity

cellscope delegates enrichment and combined decoupler activity to the sibling
`bulkscope` package through `bulkscope.tl` (`ora`, `gsea`, `score_gene_sets`, dispatched by input type). Install the
matching extra; bulkscope requires Python 3.10 or newer:

```bash
pip install -e '.[enrichment]'   # bulkscope[enrichment,activity]
```

## Inputs and contrast selection

`cs.tl.ora` and `cs.tl.gsea` read a canonical table from
`uns["cellscope"][key]`, written by `find_markers`, `find_all_markers`,
`differential_expression`, or `pseudobulk_de`. Required columns are `gene`,
`log2FoldChange`, `pvalue`, and `padj`.

A cellscope table can contain several contrasts. Select exactly one with
`group`, `comparison`, and `reference`; when more than one contrast remains,
the function raises an error instead of pooling them. For marker tables,
`group` is the compared identity and `reference` is the reference identity or
`"rest"`. For sample-level DE, `group` is the cell group and `comparison` and
`reference` are the contrasted condition levels.

`gene_id_col` maps `gene` values (normally `var_names`) through an annotation
column in `adata.var` before matching gene sets. Unmapped genes are dropped and
recorded in the provenance via `bulkscope.tl`.

## Over-representation analysis

```python
table = cs.tl.ora(
    adata,
    gene_sets="GO_Biological_Process_2023",
    key="de",
    group="T",
    comparison="post",
    reference="pre",
    direction="both",       # both, up, or down
    alpha=0.05,
    lfc_threshold=0.0,
    gene_id_col="symbol",
    key_added="ora",
)
```

Genes with a finite adjusted p-value form the tested background. Up and down
genes use the same thresholds as bulkscope: adjusted p-value below `alpha` and
log2 fold change above `lfc_threshold` or below its negative. Gene sets can be
an Enrichr library name, a GMT path, or a `{term: [genes]}` dictionary; local
resources require an explicit `resource_version`. Library retrieval happens
through `bulkscope.tl.ora` (GSEApy), and the resolved resource version, content
hash, background size, selected genes, and contrast are stored in
`uns["cellscope"][key_added]["params"]` together with a copy of the table.

The result follows the bulkscope schema: `Term`, `Overlap`, `P-value`,
`Adjusted P-value`, `Odds Ratio`, `Combined Score`, `Genes`, `Count`, `SetSize`,
`GeneRatio`, and `BgRatio`. `unit` is recorded in the provenance: `cell`
marker p-values are exploratory, whereas `sample` pseudobulk DE supports
condition inference.

## Preranked GSEA

```python
table = cs.tl.gsea(
    adata,
    gene_sets="KEGG_2021_Human",
    key="de",
    group="T",
    score="log2FoldChange",   # or "scores" / another numeric ranking column
    gene_id_col="symbol",
    key_added="gsea",
    return_profiles=True,
)
```

The full finite ranking column is used; genes are not pre-filtered by
significance. Duplicate mapped identifiers require `duplicate_policy="mean"`.
The result table is stored in `uns["cellscope"]["gsea"]["table"]` and the
running-score profiles in `uns["cellscope"]["gsea"]["profiles"]`; both survive
an `.h5ad` round trip.

## Gene-set scoring

```python
scores = cs.tl.score_gene_sets(
    adata,
    gene_sets=gene_sets,
    method="ssgsea",          # or "gsva"
    resource_version="signature-v1",
)
```

Uses log1p-normalized `X` or an explicit normalized `layer`; the `counts`
layer is rejected. Scores are stored as a cells x terms DataFrame in
`obsm["score_ssgsea"]` or `obsm["score_gsva"]` and recorded in
`uns["cellscope"]`. Pass GSEApy size options through `backend_options` when
small gene sets need a lower `min_size`, for example
`backend_options={"min_size": 2}`.

## Decoupler networks and activity

```python
net = cs.tl.network("collectri", organism="human")
scores = cs.tl.consensus_activity(
    adata,
    net,
    methods=("ulm", "mlm", "viper", "aucell"),
    resource_version=net.attrs["bulkscope"]["resource_version"],
)
table = cs.tl.activity_de(
    adata,
    groupby="cell_type",
    activity_key="activity_consensus",
)
```

`network` retrieves a decoupler resource with source/target/weight columns and
provenance. `consensus_activity` runs normalized expression (`X` or a
normalized `layer`) through at least two decoupler methods and stores scores
and adjusted p-values in `obsm`, with parameters recorded in `uns`. The
existing `cs.tl.activity` method list also accepts `zscore`.
`activity_de` tests each activity feature between groups with the bulkscope pairwise
contract (two-sided Wilcoxon by default, all pairs unless `comparisons` is
given, optional `paired=True` and multiple-testing correction).

## Plots

All new plots accept stored AnnData results or DataFrames and follow the
package's explicit export convention (`filename`, `outdir`, `formats`, `dpi`,
`show`):

| Function | Input | Output |
| --- | --- | --- |
| `cs.pl.enrichment(adata, key="ora", kind="dot"\|"bar")` | ORA table | GeneRatio/Count/-log10 adjusted p-value dot plot or bar plot |
| `cs.pl.gsea_dotplot(adata, key="gsea")` | GSEA table | NES on x with FDR mapped to colour and size |
| `cs.pl.gsea(adata, term=..., key="gsea")` | GSEA profiles | Running enrichment score over hits and rank strip |
| `cs.pl.gsea_ridge(adata, key="gsea")` | GSEA profiles | Running-score density ridges for top terms |
| `cs.pl.activity_heatmap(adata, key=...)` | `obsm` score matrix | Sample or group-mean heat map with optional z-scoring |

Styling (palette, fonts, grid, up/down colours) uses the bulkscope theme. Set it
with `mr.pl.set_theme(...)` or temporarily with `with mr.pl.use_theme(...):`
when custom colours are needed.
