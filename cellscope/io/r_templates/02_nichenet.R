input_dir <- "."
output_dir <- "nichenet_results"
group_col <- "cell_type"
receiver <- "Tumor"
senders <- c("T cell", "Myeloid")
# The target gene set should come from sample-level DE in the receiver.
geneset_file <- "receiver_targets.txt"
ligand_target_file <- "ligand_target_matrix.rds"
ligand_receptor_file <- "lr_network.rds" # Requires from and to columns.
expression_fraction <- 0.10

source(file.path(input_dir, "load_bundle.R"))
stopifnot(requireNamespace("nichenetr"), expression_fraction > 0, expression_fraction <= 1)
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
sce <- load_bundle(input_dir)
meta <- as.data.frame(SummarizedExperiment::colData(sce))
stopifnot(group_col %in% names(meta), !anyNA(meta[[group_col]]),
          receiver %in% meta[[group_col]], all(senders %in% meta[[group_col]]),
          !receiver %in% senders)
x <- SummarizedExperiment::assay(sce, "counts")
prior <- readRDS(ligand_target_file)
lr <- readRDS(ligand_receptor_file)
stopifnot(all(c("from", "to") %in% colnames(lr)), !is.null(rownames(prior)),
          !is.null(colnames(prior)))
expressed <- function(labels) {
  cells <- meta[[group_col]] %in% labels
  rownames(x)[Matrix::rowMeans(x[, cells, drop=FALSE] > 0) >= expression_fraction]
}
background <- intersect(expressed(receiver), rownames(prior))
geneset <- intersect(scan(geneset_file, what=character(), quiet=TRUE), background)
potential_ligands <- intersect(unique(lr$from[lr$from %in% expressed(senders) &
                                             lr$to %in% expressed(receiver)]), colnames(prior))
stopifnot(length(geneset) > 0, length(setdiff(background, geneset)) > 0, length(potential_ligands) > 0)
saveRDS(list(geneset=geneset, background=background, ligands=potential_ligands,
             receiver=receiver, senders=senders), file.path(output_dir, "01_inputs.rds"))
activities <- nichenetr::predict_ligand_activities(
  geneset=geneset, background_expressed_genes=background,
  ligand_target_matrix=prior, potential_ligands=potential_ligands)
write.csv(activities, file.path(output_dir, "ligand_activities.csv"), row.names=FALSE)
saveRDS(activities, file.path(output_dir, "02_activities.rds"))
# Ranking uses the receiver DE geneset. Run separate exports for condition-specific inputs.
save_session(output_dir)
