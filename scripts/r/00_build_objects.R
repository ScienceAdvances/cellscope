# Run from the exported bundle directory, or edit input_dir.
input_dir <- "."
output_dir <- "r_objects"
write_seurat <- FALSE
source(file.path(input_dir, "load_bundle.R"))
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
sce <- load_bundle(input_dir)
saveRDS(sce, file.path(output_dir, "sce.rds"))
if (write_seurat) saveRDS(bundle_seurat(input_dir), file.path(output_dir, "seurat.rds"))
save_session(output_dir)
