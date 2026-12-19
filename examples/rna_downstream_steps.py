"""Independent sections for existing native Python backends.

Install the individual extras for the sections you use, then edit biological
choices and local database paths. Each expensive step has an explicit checkpoint.
"""

import pickle
from pathlib import Path

import pandas as pd

import cellscope as cs

output = Path("downstream")
output.mkdir(exist_ok=True)
adata = cs.io.read_h5ad("results/03_annotated.h5ad")

# Communication through LIANA. This uses log-normalized RNA, retaining all genes.
interactions = cs.tl.communication(adata, groupby="cell_type", method="rank_aggregate")
interactions.to_csv(output / "liana.csv", index=False)

# NicheNetPy needs named model priors and a receiver-specific differential geneset.
prior = pd.read_parquet("ligand_target_matrix.parquet")
geneset = pd.read_csv("receiver_targets.txt", header=None)[0].tolist()
background = pd.read_csv("receiver_background.txt", header=None)[0].tolist()
ligands = pd.read_csv("sender_ligands.txt", header=None)[0].tolist()
activities = cs.tl.nichenet(geneset, background, ligands, prior, backend="python")
activities.to_csv(output / "nichenet_activities.csv", index=False)

# PAGA/DPT. Root ID must be chosen using biological evidence.
root_cell = "replace_with_actual_cell_id"
cs.tl.trajectory(adata, groupby="cell_type", root=root_cell)
cs.io.write(adata, output / "trajectory.h5ad")
cs.pl.embedding(adata, color="dpt_pseudotime", filename="pseudotime", outdir=output)
# Palantir requires its own specified root. scVelo requires spliced/unspliced layers.
# See docs/rna_methods.md for the existing separate entry points.

# Regulatory networks. All database species and gene symbols must match.
tfs = pd.read_csv("transcription_factors.txt", header=None)[0].tolist()
edges = cs.tl.grn(adata, tf_names=tfs, method="grnboost2")
edges.to_csv(output / "grn_edges.csv", index=False)
# Resume from the saved edges when the expensive inference has already finished.
edges = pd.read_csv(output / "grn_edges.csv")
motifs, regulons = cs.tl.scenic_regulons(
    adata, edges, ranking_databases={"cisTarget": "rankings.feather"},
    motif_annotations="motifs.tbl",
)
motifs.to_csv(output / "motifs.csv")
with (output / "regulons.pkl").open("wb") as stream:
    pickle.dump(regulons, stream)
scores = cs.tl.regulon_activity(adata, regulons)
scores.to_csv(output / "regulon_activity.csv")
cs.io.write(adata, output / "regulatory.h5ad")

# CNV. Supply species/build-matched chromosome, start, end columns in var first.
cs.tl.infercnv(adata, output_dir=output / "infercnv",
               reference_key="cell_type", reference_cat=["T cell", "B cell"],
               groupby="cell_type")
