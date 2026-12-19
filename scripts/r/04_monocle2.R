input_dir <- "."
output_dir <- "monocle2_results"
ordering_genes_file <- "ordering_genes.txt"
root_state <- NULL # After inspecting 02_unrooted.rds, set a state and resume from it.
resume_unrooted <- FALSE
seed <- 0L

source(file.path(input_dir, "load_bundle.R"))
stopifnot(requireNamespace("monocle"), requireNamespace("Biobase"))
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
if (resume_unrooted) {
  cds <- readRDS(file.path(output_dir, "02_unrooted.rds"))
} else {
  sce <- load_bundle(input_dir)
  genes <- as.data.frame(SummarizedExperiment::rowData(sce))
  if (!"gene_short_name" %in% names(genes)) genes$gene_short_name <- rownames(sce)
  cds <- monocle::newCellDataSet(SummarizedExperiment::assay(sce, "counts"),
    phenoData=Biobase::AnnotatedDataFrame(as.data.frame(SummarizedExperiment::colData(sce))),
    featureData=Biobase::AnnotatedDataFrame(genes),
    expressionFamily=monocle::negbinomial.size())
  cds <- monocle::estimateSizeFactors(cds)
  cds <- monocle::estimateDispersions(cds)
  ordering <- intersect(scan(ordering_genes_file, what=character(), quiet=TRUE), rownames(cds))
  stopifnot(length(ordering) >= 2)
  cds <- monocle::setOrderingFilter(cds, ordering)
  saveRDS(cds, file.path(output_dir, "01_prepared.rds"))
  set.seed(seed)
  cds <- monocle::reduceDimension(cds, max_components=2, method="DDRTree")
  cds <- monocle::orderCells(cds)
  saveRDS(cds, file.path(output_dir, "02_unrooted.rds"))
}
save_plot(monocle::plot_cell_trajectory(cds, color_by="State"), output_dir, "states")
save_session(output_dir)
if (is.null(root_state)) stop("Inspect states, set root_state and resume_unrooted=TRUE.")
stopifnot(root_state %in% Biobase::pData(cds)$State)
cds <- monocle::orderCells(cds, root_state=root_state)
saveRDS(cds, file.path(output_dir, "03_rooted.rds"))
result <- data.frame(cell_id=rownames(Biobase::pData(cds)),
                     Biobase::pData(cds)[, c("State", "Pseudotime"), drop=FALSE])
write.table(result, file.path(output_dir, "pseudotime.tsv"), sep="\t", quote=TRUE, row.names=FALSE)
save_plot(monocle::plot_cell_trajectory(cds, color_by="Pseudotime"), output_dir, "pseudotime")
