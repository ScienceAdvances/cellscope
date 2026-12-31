# Review single-cell results

Use the Python [gallery script](../examples/analysis_review.py) to recreate every figure
and its CSV tables. Run these commands from the checkout in a Python 3.12 environment.

```sh
python -m pip install -e '.[clustering,differential]' rdata==1.1.0
curl -fL https://raw.githubusercontent.com/zhanghao-njmu/SCP/main/data/pancreas_sub.rda -o SCP.rda
MPLBACKEND=Agg python examples/analysis_review.py --scp SCP.rda --paired-de --outdir review
```

The first three figures use 1,000 pancreatic cells from [SCP](https://github.com/zhanghao-njmu/SCP).
The input Git blob was `69dd0d3eca5cabc3efc65158bb45a466623cab9c`.
The Python reader traverses the stored fields directly. Warnings about missing
Seurat class constructors are expected. Omit `--paired-de` and the differential
extra to run only the pancreas panels. The rest use a separate simulation.

## Check labels against markers

![Neighbor vote and marker conflicts in the pancreatic example](images/analysis/review.png)

The example omits the review markers when building a 15-neighbor expression graph.
Votes from existing labels stand in for prediction scores. They cannot provide
an independent estimate of annotation accuracy. With your own AnnData, supply
a probability matrix with named columns and a matching marker panel for every
class. For an array, pass class names in column order through `labels`.

```python
import cellscope as cs

review = cs.tl.annotation_review(
    a, groupby="leiden", key="celltypist_probabilities", markers=panels,
    layer="lognorm", min_score=0.5, min_margin=0.1,
)
cs.pl.annotation_review(a, review)
```

Each marker score averages variable genes standardized across cells.
A unique winning panel above `min_support` can conflict with the top prediction.
A low score or small margin flags uncertainty independently. The scatter shows
conflicts first when both apply. The table preserves both flags and the original
prediction. `review_label` becomes Unknown for either flag. Inspect absent or
weak marker support separately using `marker_label` and `marker_score`.

## Inspect stability before choosing a Leiden resolution

![Mean and minimum agreement at six resolutions](images/analysis/stability.png)

```python
summary, labels = cs.tl.resolution_stability(
    a, resolutions=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2], repeats=5, random_state=11
)
cs.pl.resolution_stability(summary)
```

Five 80% induced subsamples of the same graph give ten pairwise adjusted
Rand indices per resolution, each on the intersecting cells. Cluster count
and smallest cluster size come from the full graph. Inspect these alongside
marker coherence. A single cluster can have perfect stability.

## Trace absorption into named terminal states

![Absorption into four labeled sets on the same UMAP](images/analysis/absorption.png)

```python
probs = cs.tl.fate_probabilities(
    a, terminal_key="SubCellType", terminal_states=["Alpha", "Beta", "Delta", "Epsilon"]
)
cs.pl.fate_map(a, ncols=2)
```

Rows of `obsp[transition_key]` specify outgoing weights. Each terminal cell is
absorbing. The symmetric example measures graph accessibility only. Use a
directional transition graph or supply a pseudotime column to suppress backward
edges when justified. Mass trapped outside known endpoints remains in
`obs["fate_unresolved"]`. Entropy includes that mass. The sparse direct solve
can consume considerable memory on large connected graphs.

## Inspect simulated trajectories and donor effects

![Early, middle and late fitted expression modules](images/analysis/modules.png)

```python
trends = cs.tl.dynamic_features(sim, genes, branch="lineage", pseudotime="pseudotime")
modules = cs.tl.trajectory_modules(trends, branch="A", n_modules=3)
cs.pl.trajectory_modules(trends, modules)
```

Ward clustering groups standardized time profiles within a branch. Thin curves
represent individual genes and the thick curve is their mean. Incomplete and
constant profiles remain Unassigned. Module numbers follow peak order.

![Neighbor mixing and label retention for six cell types](images/analysis/mixing.png)

`tl.integration_metrics` accepts existing representations and graphs. Set
`condition_key` to warn when every batch maps to a single condition. Check
`covered`, `n_cells` and `n_batches` alongside `pl.integration_metrics`.
The simulated embedding was generated from labels, so high label retention is
expected.

![Simulated paired pseudobulk effects by cell type](images/analysis/effects.png)

The script fits PyDESeq2 with `~ donor_id + condition` to 12 samples from six
donors. The small simulated gene panel can trigger the mean dispersion trend
fallback. G1 was increased in T cells by construction.

```python
grid = cs.tl.effect_patterns(de, comparison="Post", reference="Pre")
cs.pl.effect_dotplot(grid, top_n=12)
terms = cs.tl.effect_patterns(gsea, feature="Term", effect="NES", adjusted="FDR q-val")
cs.pl.effect_dotplot(terms)
```

Use one result row per feature and `group` for a single contrast, method and
statistical unit. Color represents effect, size represents adjusted significance
and outlines mark hits. A cross means untested. Existing adjustments are preserved.

## Review communication, regulation and abundance

```python
scores = cs.tl.communication_by_sample(a, groupby="cell_type", sample_col="sample_id")
pairs = cs.tl.communication_recurrence(scores, samples=a.obs["sample_id"].unique())
cs.pl.interaction_network(pairs.query("coverage >= 0.75"))
cs.pl.interaction_network(edges, source="TF", target="target", weight="importance")
activity = cs.tl.regulon_summary(a, groupby="cell_type", sample_key="sample_id")
```

The optional LIANA backend runs on sample copies. Existing long-form results
can go straight to `communication_recurrence`. Supply the full sample list
after reloading a CSV. Coverage counts tested samples over the whole cohort.
Recurrence counts hits among tested samples. The default magnitude rank cutoff
is descriptive. Edge widths sum positive weights by directed pair.
Regulon summaries give each observed sample equal weight within a group.

```python
cs.pl.abundance(cs.tl.milo_results(milo_mdata))
cs.pl.abundance(cs.tl.coda_results(effects, credible=decisions, covariate=term))
```

Use fitted results from [Pertpy Milo](https://pertpy.scverse.org/en/stable/_modules/pertpy/tools/_milo.html)
with neighborhood coordinates in `varm["X_milo_graph"]`. Milo uses spatial FDR.
For scCODA pass the effect table and a boolean Series of posterior decisions
indexed by cell type, optionally with covariate as the outer index. Filled
points indicate credible effects. The adapters have fixture tests only.
These optional backends are outside the gallery script.
