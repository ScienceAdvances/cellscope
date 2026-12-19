# Portable reader. No Seurat dependency when loading an SCE.
metadata_frame <- function(path) {
  x <- jsonlite::fromJSON(path, simplifyVector=FALSE)
  result <- data.frame(row.names=unlist(x$index, use.names=FALSE))
  for (key in names(x$columns)) {
    spec <- x$columns[[key]]
    values <- lapply(spec$values, function(v) if (is.null(v)) NA else v)
    values <- unlist(values, use.names=FALSE)
    if (spec$kind == "category") {
      codes <- as.integer(values)
      values <- factor(codes, levels=seq_along(spec$levels)-1L,
                       labels=unlist(spec$levels), ordered=isTRUE(spec$ordered))
    } else if (spec$kind == "logical") {
      values <- as.logical(values)
    } else if (spec$kind == "numeric") {
      values <- as.numeric(values)
    } else {
      values <- as.character(values)
    }
    result[[key]] <- values
  }
  result
}

load_bundle <- function(folder) {
  manifest <- jsonlite::fromJSON(file.path(folder, "manifest.json"))
  stopifnot(manifest$schema_version == 1)
  obs <- metadata_frame(file.path(folder, "obs.json"))
  var <- metadata_frame(file.path(folder, "var.json"))
  read_matrix <- function(name) {
    x <- as(Matrix::readMM(file.path(folder, name)), "CsparseMatrix")
    stopifnot(nrow(x) == nrow(var), ncol(x) == nrow(obs))
    dimnames(x) <- list(rownames(var), rownames(obs))
    x
  }
  sce <- SingleCellExperiment::SingleCellExperiment(
    assays=list(counts=read_matrix("counts.mtx"), logcounts=read_matrix("logcounts.mtx")),
    colData=obs, rowData=var)
  for (key in names(manifest$reductions)) {
    x <- as.matrix(utils::read.table(file.path(folder, manifest$reductions[[key]]),
                                    sep="\t", header=FALSE, check.names=FALSE))
    stopifnot(nrow(x) == ncol(sce))
    rownames(x) <- colnames(sce)
    SingleCellExperiment::reducedDim(sce, sub("^X_", "", key)) <- x
  }
  S4Vectors::metadata(sce)$cellscope <- manifest
  sce
}

bundle_seurat <- function(folder) {
  sce <- load_bundle(folder)
  obj <- SeuratObject::CreateSeuratObject(
    counts=SummarizedExperiment::assay(sce, "counts"),
    meta.data=as.data.frame(SummarizedExperiment::colData(sce)))
  # Seurat can rename feature IDs. Refuse silent conversion.
  stopifnot(identical(rownames(obj), rownames(sce)), identical(colnames(obj), colnames(sce)))
  features <- as.data.frame(SummarizedExperiment::rowData(sce))
  if (ncol(features)) obj[["RNA"]] <- SeuratObject::AddMetaData(obj[["RNA"]], features)
  obj@misc$cellscope <- S4Vectors::metadata(sce)$cellscope
  obj <- SeuratObject::SetAssayData(obj, assay="RNA", layer="data",
                                  new.data=SummarizedExperiment::assay(sce, "logcounts"))
  for (key in SingleCellExperiment::reducedDimNames(sce)) {
    x <- SingleCellExperiment::reducedDim(sce, key)
    prefix <- paste0(gsub("[^A-Za-z0-9]", "", toupper(key)), "_")
    colnames(x) <- paste0(prefix, seq_len(ncol(x)))
    obj[[key]] <- SeuratObject::CreateDimReducObject(embeddings=x, key=prefix, assay="RNA")
  }
  obj
}

save_session <- function(folder) {
  dir.create(folder, recursive=TRUE, showWarnings=FALSE)
  writeLines(capture.output(sessionInfo()), file.path(folder, "sessionInfo.txt"))
}

save_plot <- function(plot, folder, name, width=7, height=5) {
  for (ext in c("pdf", "png")) {
    ggplot2::ggsave(file.path(folder, paste0(name, ".", ext)),
                   plot=plot, width=width, height=height, dpi=300)
  }
}
