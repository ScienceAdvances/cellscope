input_dir <- "."
output_dir <- "infercnv_results"
group_col <- "cell_type"
reference_groups <- c("T cell", "B cell")
gene_order_file <- "gene_order.tsv" # No header. gene, chromosome, start, end.
cutoff <- 0.1 # 10x. Review for other technologies.
n_threads <- 1L
use_hmm <- FALSE

source(file.path(input_dir, "load_bundle.R"))
stopifnot(requireNamespace("infercnv"))
sce <- load_bundle(input_dir)
meta <- as.data.frame(SummarizedExperiment::colData(sce))
stopifnot(group_col %in% names(meta), !anyNA(meta[[group_col]]),
          all(reference_groups %in% meta[[group_col]]))
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
annotations <- data.frame(cell_id=colnames(sce), group=as.character(meta[[group_col]]))
annotation_file <- file.path(output_dir, "annotations.tsv")
write.table(annotations, annotation_file, quote=FALSE, sep="\t",
            row.names=FALSE, col.names=FALSE)
obj <- infercnv::CreateInfercnvObject(
  raw_counts_matrix=SummarizedExperiment::assay(sce, "counts"),
  annotations_file=annotation_file, delim="\t", gene_order_file=gene_order_file,
  ref_group_names=reference_groups)
saveRDS(obj, file.path(output_dir, "01_input.rds"))
obj <- infercnv::run(obj, cutoff=cutoff, out_dir=output_dir,
                    cluster_by_groups=TRUE, denoise=TRUE, HMM=use_hmm,
                    num_threads=n_threads)
saveRDS(obj, file.path(output_dir, "02_result.rds"))
save_session(output_dir)
