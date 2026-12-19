input_dir <- "."
output_dir <- "copykat_results"
capture_col <- "sample_id"
normal_celltype_col <- "cell_type"
normal_celltypes <- c("T cell", "B cell")
genome <- "hg20" # CopyKAT uses its own genome codes.
n_cores <- 1L
seed <- 0L

source(file.path(input_dir, "load_bundle.R"))
stopifnot(requireNamespace("copykat"))
sce <- load_bundle(input_dir)
meta <- as.data.frame(SummarizedExperiment::colData(sce))
stopifnot(all(c(capture_col, normal_celltype_col) %in% names(meta)),
          !anyNA(meta[[capture_col]]), !anyNA(meta[[normal_celltype_col]]))
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
captures <- unique(as.character(meta[[capture_col]]))
write.csv(data.frame(capture=captures, directory=sprintf("capture_%03d", seq_along(captures))),
          file.path(output_dir, "captures.csv"), row.names=FALSE)
for (i in seq_along(captures)) {
  cells <- rownames(meta)[meta[[capture_col]] == captures[i]]
  normal <- cells[meta[cells, normal_celltype_col] %in% normal_celltypes]
  stopifnot(length(normal) > 0)
  folder <- normalizePath(output_dir)
  folder <- file.path(folder, sprintf("capture_%03d", i))
  dir.create(folder, showWarnings=FALSE)
  x <- SummarizedExperiment::assay(sce, "counts")[, cells, drop=FALSE]
  old <- getwd()
  setwd(folder)
  set.seed(seed)
  fit <- tryCatch(copykat::copykat(rawmat=x, id.type="S", genome=genome,
    norm.cell.names=normal, n.cores=n_cores, sam.name="capture", output.seg=TRUE,
    plot.genes=TRUE), finally=setwd(old))
  saveRDS(fit, file.path(folder, "copykat.rds"))
  prediction <- fit$prediction
  stopifnot(all(prediction$cell.names %in% cells))
  prediction$cell_id <- prediction$cell.names
  write.table(prediction, file.path(folder, "predictions.tsv"), sep="\t", quote=TRUE, row.names=FALSE)
}
save_session(output_dir)
