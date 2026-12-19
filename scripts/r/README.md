# Independent R analyses

Run scripts from an exported bundle directory, or edit each script's input_dir.
The bundle contains identical editable templates, so an installed Python package
can prepare these workflows without a source checkout.

Start with 00_build_objects.R. Each analysis has its own output directory and
sessionInfo. Install required R packages separately. No script installs software
or downloads reference databases. Edit biological choices at the top before use.

CellChat checkpoints are per condition. NicheNet requires local species-matched
priors and a receiver-specific DE target list. Monocle3 requires explicit root
cell IDs. Monocle2 first writes an unrooted graph, then can resume with root_state.
CopyKAT runs per capture and requires explicit reference cell types. Reuse a
checkpoint only when the inputs and parameters match the original run.
