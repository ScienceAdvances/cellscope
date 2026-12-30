# Multisample analysis and visualization in Python

Use these functions with AnnData or the selected RNA modality of MuData.
They use Matplotlib, SciPy, NumPy, pandas and the existing Scanpy stack.
They do not start R, import rpy2, fetch a model or download a dataset.
A real-data gallery built from GSE155698 (PDAC scRNA-seq, PNG and PDF) is in
[pdac_gallery.md](pdac_gallery.md).

## Run the gallery

From the repository root, use a Python 3.12 environment. The example was
tested with Scanpy 1.12.6, NumPy 2.3.5 and pandas 2.3.3. The NumPy constraint
avoids a removed NumPy alias used by Numba 0.63.0b1 in the test environment.

```bash
python -m pip install -e . "numpy==2.3.5" "pandas==2.3.3"
python examples/python_gallery.py gallery
```

For actual model fitting on the same simulated data, install the optional
Python differential analysis backend and run the extended example.

```bash
python -m pip install -e ".[differential]" "numpy==2.3.5" "pandas==2.3.3"
python examples/python_gallery.py gallery --paired-de
```

The gallery creates synthetic expression, coordinates, time and branch labels
for 4,800 cells, six paired donors and two conditions. These inputs demonstrate
plotting and data flow. They do not validate biological conclusions. PyDESeq2
can warn and fall back to a mean dispersion trend on these simulated counts.
The script writes PNG, PDF and CSV files. Each individual plotting call saves
only when given a filename. Pass an existing Matplotlib axis (or one axis per
panel), or reuse the returned axes for further editing.

## Inspect quality and compare cell populations

```python
import cellscope as cs

a = cs.io.toy_rna(n_cells=480)
cs.pp.filter_qc(a, layer="counts", batch_key="sample_id", filter=False)
qc_axes = cs.pl.qc_report(a)
yield_by_sample = qc_axes[0].cellscope_table
thresholds = qc_axes[0].cellscope_thresholds
failures = qc_axes[2].cellscope_table

meta = dict(condition_col="condition", donor_col="donor_id")
counts = cs.tl.cell_composition(a, groupby="cell_type", **meta)
cs.pl.cell_composition(counts)
cs.pl.sample_plot(counts, order=["pre", "post"], **meta)
tests = cs.tl.composition_test(counts, comparison="post", reference="pre", **meta)
cs.pl.composition_effects(tests, comparison="post", reference="pre")
samples = cs.tl.sample_expression(a, ["G1", "G2"], min_cells=10, **meta)
ax = cs.pl.sample_plot(samples, group="T", gene="G1", value="cpm",
                       order=["pre", "post"], **meta)
ax.cellscope_table.to_csv("T_G1.csv", index=False)
```

- The QC report uses the saved pre-filter events when available. Each excluded
  cell contributes to one exact combination of failed gates. With only
  `qc_pass`, the report describes the available cells and marks unknown reasons.
  Passing `filter=False` above records gates without removing cells.
- The composition denominator is the number of annotated cells in each sample.
  Observed samples with no cells in a group contribute zero to composition.
- For expression, `absent`, `low_cells` and `zero_depth` preserve the row and
  omit estimates. `ok` rows report the percentage of cells with positive counts
  and CPM using the sum over **all** genes in that sample and group.
- Each point is a sample. Black bars show medians. Lines join the same donor at
  adjacent observed conditions. The title reports the number observed at all
  conditions. Incomplete donors remain visible. The separate paired test uses
  complete pairs. Its effect plot uses percentage points and the supplied FDR.
  The marginal composition test is exploratory.

## Plot expression and markers

The palette design draws on [SCP](https://github.com/zhanghao-njmu/SCP) and
[scop](https://github.com/mengxu98/scop). The default categorical cycle uses
16 custom colors and extends to larger panels. For categorical observation
columns the new plots honor stored Scanpy colors, with explicit mappings taking
priority. Generate a mapping once and reuse it for independently sliced objects.

```python
colors = cs.pl.palette(a.obs["cell_type"].unique(), name="Paired")
cs.pp.normalize(a)
cs.pl.feature_distribution(a, ["G1", "G2"], palette=colors, kind="ridge")
cs.pl.group_heatmap(a, {"First": ["G1", "G2"], "Second": ["G3"]},
                    sample_col="sample_id", annotations=["condition", "donor_id"])
```

For an existing UMAP, reuse its coordinates across all panels.

```python
cs.pl.split_embedding(a, split_by="condition", labels=True, palette=colors)
axes = cs.pl.split_embedding(a, features=["G1", "G2"], split_by="condition",
                             quantiles=(0, .99), max_cells=20000, random_state=5,
                             filename="expression", formats=("png", "pdf", "svg"))
```

The embedding uses Spectral_r by default. Shared limits come from all cells for
each feature. `ax.cellscope_cells` records the display sample before sorting
points by expression. `ax.cellscope_limits` records the displayed range.
Specify an expression layer or use X. Numeric observation columns are accepted
for feature panels, distributions and trends. Gene names take precedence.

For `feature_distribution`, choose violin, stacked_violin, box or ridge.
These describe cell distributions. Use sample-level models for condition tests.
Pass `markers=ranked_table` and `top_n=5` to `group_heatmap` to take the first
five unique genes per group in input order. Duplicate markers belong to their
first block. Each column contains cell means within the displayed group or
group × sample. Missing combinations stay grey. Retrieve the underlying means,
cell counts, unavailable features and display matrix from `cellscope_means`,
`cellscope_counts`, `cellscope_missing` and `cellscope_table` on the axis.

## Read existing model and trajectory results

| Input | API | Interpretation |
| --- | --- | --- |
| Sample-level differential results | `pl.volcano(de, group="T", top_n=5)`, `pl.ma_plot(de, group="T")` | Select a single comparison and reference. MA defaults to positive baseMean on a log axis. For already logged abundance, set log_x=False. Zero probabilities are floored only for display. |
| Several groups, same contrast | `tl.de_summary(de)`, `pl.effect_heatmap(de)` | Summarize tested groups, positive and negative hits. A hit in one group alone does not establish an interaction. Dots mark the supplied adjusted threshold. Grey marks missing results. Use feature, effect and pvalue to select pathway columns. |
| CellTypist or scANVI probabilities | `tl.annotation_confidence(a, key="celltypist_probabilities", groupby="leiden")` | Inspect the top two labels, score, margin and fraction of the cluster with the same prediction. Supply labels for unnamed arrays. Agreement is not accuracy. |
| Existing embeddings or neighborhood graphs | `tl.integration_metrics(a, batch_key="batch", label_key="cell_type", representations=["X_pca"], graphs=["connectivities"])` | Compare cross-batch edge mass and same-label mass per class. Use nonnegative similarity weights. Check coverage and batch imbalance before interpreting the metrics. |
| Adjacent clusterings | `tl.cluster_transitions(a, keys)`, `pl.cluster_tree(a, keys)` | Pass ordered observation column names. Node areas reflect abundance and line widths reflect the fraction leaving each source cluster. These are overlaps, not inferred ancestry. |
| Scanpy PAGA | `pl.paga(a, threshold=.1)` | Draw saved connectivity at the median coordinates of each group. Keep the categorical order used to compute the graph. |
| LIANA result table | `pl.communication(table)`, `pl.communication(table, kind="count")` | Supply one result per sender, receiver, ligand and receptor from one run. Rank defaults to lower first. Set lower_better=False for a higher-is-better score. The count view counts supplied rows after any upstream filtering. |

For an existing pseudotime column, use the following workflow.

```python
trends = cs.tl.dynamic_features(a, ["G1", "G2"], pseudotime="dpt_pseudotime",
                                branch="lineage", bins=30, min_cells=5)
cs.pl.dynamic_plot(trends)
cs.pl.dynamic_heatmap(trends, branch="A")
```

The trajectory summary uses count-weighted smoothing splines on shared bins.
At least five consecutive supported bins are needed for each fitted segment.
Gaps are preserved. The heatmap selects large fitted amplitudes, orders rows by
peak time and displays row z-scores. This ranking is descriptive and supplies
no branch-specific significance test.
