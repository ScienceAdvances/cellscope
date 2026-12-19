"""Run sections interactively after editing paths, columns and biological choices."""

from pathlib import Path

import pandas as pd

import cellscope as cs

output = Path("results")
output.mkdir(exist_ok=True)
adata = cs.io.read_h5ad("input.h5ad")
sample_col = "sample_id"
celltype_col = "cell_type"
condition_col = "condition"

# 1. QC. Preserve unmodified full-gene raw UMI counts.
# If input.X already holds normalized values, supply the original counts layer.
if "counts" not in adata.layers:
    raise ValueError("Provide raw counts in layers['counts'] before starting")
cs.pp.qc(adata, layer="counts", min_genes=200)
adata = cs.pp.filter_cells(adata)
# Optional R doublet removal. Review per-capture cell numbers before enabling.
# adata = cs.pp.scDblFinder(adata, layer="counts", batch_key=sample_col, remove_doublets=True)
cs.io.write(adata, output / "01_qc.h5ad")

# 2. Native Python clustering. HVG selection retains all genes in the object.
cs.pp.normalize(adata, layer="counts")
cs.pp.highly_variable_genes(adata, n_top_genes=2000, batch_key=sample_col)
cs.tl.pca(adata, mask_var="highly_variable", n_comps=30)
cs.pp.neighbors(adata, n_pcs=30)
cs.tl.umap(adata, random_state=0)
cs.tl.leiden(adata, flavor="igraph", directed=False, random_state=0)
cs.pl.embedding(adata, color="leiden", filename="clusters", outdir=output)
cs.io.write(adata, output / "02_clustered.h5ad")

# 3. Cluster markers and annotation. Edit cluster_labels.tsv after inspecting markers.
markers = cs.tl.find_all_markers(adata, groupby="leiden")
markers.to_csv(output / "cluster_markers.csv", index=False)
labels = pd.read_csv("cluster_labels.tsv", sep="\t", dtype=str)
cs.tl.annotate(adata, dict(zip(labels["cluster"], labels["cell_type"])),
               reference_key="leiden", key_added=celltype_col)
if adata.obs[celltype_col].isna().any():
    raise ValueError("Annotate all cell types before downstream analyses")
cs.io.write(adata, output / "03_annotated.h5ad")

# 4. Sample-level DE. Check independent samples and design covariates.
# Edit the comparison labels before running.
de, pdata, models = cs.tl.pseudobulk_de(
    adata, sample_col=sample_col, groups_col=celltype_col,
    design=f"~ {condition_col}", contrast=[condition_col, "treated", "control"],
    method="pydeseq2", layer="counts",
)
de.to_csv(output / "condition_de.csv", index=False)

# 5. Export full-gene inputs plus editable R workflows.
cs.io.export_r_bundle(adata, output / "r_input", counts_layer="counts")
# In R, edit the bundled parameters and run the selected analysis.
# Then align per-cell results. For branches without roots, pseudotime may be Inf.
# table = cs.io.read_r_results(adata, "results/monocle3/pseudotime.tsv")
# adata.obs["monocle3_pseudotime"] = table["pseudotime"]
