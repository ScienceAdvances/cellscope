input_dir <- "."
output_dir <- "cellchat_results"
group_col <- "cell_type"
condition_col <- "condition"
species <- "human"
min_cells <- 10L
seed <- 0L
# Change to one condition to resume only that condition.
conditions_to_run <- NULL

source(file.path(input_dir, "load_bundle.R"))
stopifnot(requireNamespace("CellChat"), species %in% c("human", "mouse"))
sce <- load_bundle(input_dir)
meta <- as.data.frame(SummarizedExperiment::colData(sce))
stopifnot(all(c(group_col, condition_col) %in% colnames(meta)),
          !anyNA(meta[[group_col]]), !anyNA(meta[[condition_col]]))
conditions <- unique(as.character(meta[[condition_col]]))
if (!is.null(conditions_to_run)) {
  stopifnot(all(conditions_to_run %in% conditions))
  conditions <- conditions_to_run
}
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
condition_map <- data.frame(condition=conditions, directory=sprintf("condition_%03d", seq_along(conditions)))
# Stable directories across selected reruns.
all_conditions <- unique(as.character(meta[[condition_col]]))
condition_map$directory <- sprintf("condition_%03d", match(conditions, all_conditions))
write.csv(condition_map, file.path(output_dir, "conditions.csv"), row.names=FALSE)
db <- if (species == "human") CellChat::CellChatDB.human else CellChat::CellChatDB.mouse
objects <- list()
for (condition in conditions) {
  folder <- file.path(output_dir, condition_map$directory[match(condition, condition_map$condition)])
  dir.create(folder, showWarnings=FALSE)
  keep <- as.character(meta[[condition_col]]) == condition
  sizes <- table(as.character(meta[[group_col]][keep]))
  write.csv(data.frame(cell_type=names(sizes), n_cells=as.integer(sizes)),
            file.path(folder, "cell_type_sizes.csv"), row.names=FALSE)
  keep <- keep & as.character(meta[[group_col]]) %in% names(sizes)[sizes >= min_cells]
  stopifnot(sum(keep) > 0)
  labels <- meta[keep, , drop=FALSE]
  labels[[group_col]] <- droplevels(factor(labels[[group_col]]))
  cc <- CellChat::createCellChat(
    object=SummarizedExperiment::assay(sce, "logcounts")[, keep, drop=FALSE],
    meta=labels, group.by=group_col)
  cc@DB <- db
  saveRDS(cc, file.path(folder, "01_input.rds"))
  cc <- CellChat::subsetData(cc)
  cc <- CellChat::identifyOverExpressedGenes(cc)
  cc <- CellChat::identifyOverExpressedInteractions(cc)
  saveRDS(cc, file.path(folder, "02_prepared.rds"))
  cc <- CellChat::computeCommunProb(cc, type="triMean", population.size=FALSE, seed.use=seed)
  cc <- CellChat::filterCommunication(cc, min.cells=min_cells)
  cc <- CellChat::computeCommunProbPathway(cc)
  cc <- CellChat::aggregateNet(cc)
  saveRDS(cc, file.path(folder, "03_cellchat.rds"))
  write.csv(CellChat::subsetCommunication(cc), file.path(folder, "interactions.csv"), row.names=FALSE)
  interactions <- CellChat::subsetCommunication(cc)
  if (nrow(interactions)) {
    save_plot(CellChat::netVisual_bubble(cc, remove.isolate=TRUE), folder, "interactions")
  }
  objects[[condition]] <- cc
}
# Unequal cell type coverage is kept explicit. Compare only shared labels.
if (length(objects) >= 2) {
  shared <- Reduce(intersect, lapply(objects, function(x) levels(x@idents)))
  writeLines(shared, file.path(output_dir, "shared_cell_types.txt"))
  merged <- CellChat::mergeCellChat(objects, add.names=names(objects))
  saveRDS(merged, file.path(output_dir, "merged.rds"))
  if (all(vapply(objects, function(x) setequal(levels(x@idents), shared), logical(1)))) {
    save_plot(CellChat::compareInteractions(merged, measure="count"), output_dir, "interaction_counts")
    save_plot(CellChat::compareInteractions(merged, measure="weight"), output_dir, "interaction_weights")
  }
  # For unequal coverage, select shared types explicitly before comparing networks.
}
save_session(output_dir)
