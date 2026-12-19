input_dir <- "."
output_dir <- "monocle3_results"
root_cells <- character() # Set actual cell IDs using biological evidence.
num_dim <- 30L
use_existing_umap <- FALSE
seed <- 0L

source(file.path(input_dir, "load_bundle.R"))
stopifnot(requireNamespace("monocle3"))
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
sce <- load_bundle(input_dir)
stopifnot(length(root_cells) > 0, all(root_cells %in% colnames(sce)))
genes <- as.data.frame(SummarizedExperiment::rowData(sce))
if (!"gene_short_name" %in% colnames(genes)) genes$gene_short_name <- rownames(sce)
cds <- monocle3::new_cell_data_set(
  SummarizedExperiment::assay(sce, "counts"),
  cell_metadata=as.data.frame(SummarizedExperiment::colData(sce)), gene_metadata=genes)
set.seed(seed)
cds <- monocle3::preprocess_cds(cds, num_dim=num_dim)
if (use_existing_umap) {
  stopifnot("umap" %in% SingleCellExperiment::reducedDimNames(sce))
  SingleCellExperiment::reducedDim(cds, "UMAP") <- SingleCellExperiment::reducedDim(sce, "umap")
} else {
  cds <- monocle3::reduce_dimension(cds)
}
cds <- monocle3::cluster_cells(cds)
saveRDS(cds, file.path(output_dir, "01_reduced.rds"))
cds <- monocle3::learn_graph(cds, use_partition=TRUE)
saveRDS(cds, file.path(output_dir, "02_graph.rds"))
cds <- monocle3::order_cells(cds, root_cells=root_cells)
saveRDS(cds, file.path(output_dir, "03_ordered.rds"))
result <- data.frame(cell_id=colnames(cds), pseudotime=monocle3::pseudotime(cds))
write.table(result, file.path(output_dir, "pseudotime.tsv"), sep="\t", quote=TRUE, row.names=FALSE)
# Infinite times indicate partitions without a reachable root.
save_plot(monocle3::plot_cells(cds, color_cells_by="pseudotime"), output_dir, "pseudotime")
writeLines(root_cells, file.path(output_dir, "root_cells.txt"))
save_session(output_dir)
