"""Compare local SCP and scop examples with the Python gallery, without refitting."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

PANELS = [
    (
        "SCP-CellDimPlot-1",
        "Cell annotation",
        "The same 1,000 UMAP coordinates, eight subtype counts and Paired colors.",
    ),
    (
        "SCP-CellDimPlot-2",
        "Corner axes",
        "Two short directional arrows replace the frame. The category order stays fixed.",
    ),
    (
        "SCP-CellDimPlot-7",
        "Numbered clusters",
        "Cluster numbers link the median locations to the right-hand legend.",
    ),
    (
        "SCP-CellDimPlot-10",
        "In-place labels",
        "Names sit at group medians with a contrasting outline. Exact label placement varies.",
    ),
    (
        "SCP-FeatureDimPlot-1",
        "Positive cell-cycle scores",
        "122 of 1,000 cells have a positive G2M score. Only those cells enter the color scale.",
    ),
    (
        "SCP-FeatureDimPlot-2",
        "Full score range",
        "The background cutoff is disabled. Negative scores are visible, while the positive cell count is unchanged.",
    ),
    (
        "SCP-FeatureDimPlot-3",
        "Unframed feature map",
        "The title, corner axes and short color bar leave room for the full embedding.",
    ),
    (
        "SCP-CellStatPlot-1",
        "Cell cycle by subtype",
        "The 239 ductal cells comprise 82 G1, 106 S and 51 G2M cells. Empty segment labels are omitted.",
    ),
    (
        "scop-CellStatPlot-1",
        "Cell cycle by subtype",
        "The scop dataset contains 253 ductal cells. Stacks follow the original phase order and use the Chinese palette.",
    ),
    (
        "SCP-CellStatPlot-3",
        "Counts by subtype",
        "Bar heights are cell counts. Every group retains a position for each observed phase.",
    ),
    (
        "scop-CellStatPlot-3",
        "Counts by subtype",
        "Alternating backgrounds and a shared count axis separate the eight subtype groups.",
    ),
    (
        "scop-CellStatPlot-4",
        "Parent annotation bands",
        "Each strip identifies the broad cell type. Bar colors separately encode phase.",
    ),
    (
        "scop-CellStatPlot-5",
        "Overall composition",
        "All cells are pooled. G1, S and G2M contain 790, 141 and 69 cells respectively.",
    ),
    (
        "SCP-FeatureStatPlot-1",
        "Violin distributions",
        "The SCP object stores raw Fev counts. The upper end of the observed range is 30.",
    ),
    (
        "scop-FeatureStatPlot-1",
        "Violin distributions",
        "The scop example uses library normalization followed by log1p. The density estimator can differ slightly.",
    ),
    (
        "SCP-FeatureStatPlot-3",
        "Box distributions",
        "Boxes show quartiles. Whiskers use the 1.5 IQR rule. White points mark medians.",
    ),
    (
        "scop-FeatureStatPlot-3",
        "Narrow box distributions",
        "The narrow boxes retain the group colors. The displayed Fev values use the log-normalized layer.",
    ),
    (
        "scop-FeatureStatPlot-5",
        "Binned expression counts",
        "Each feature uses 14 right-closed bins, including the minimum. Bubble area follows the number of cells and the size legend is panel-specific.",
    ),
    (
        "SCP-CellDensityPlot-1",
        "Sox9 density",
        "The x axis shows raw Sox9 counts. The groups share a bandwidth and a vertical scale.",
    ),
    (
        "scop-CellDensityPlot-1",
        "Sox9 density",
        "The x axis shows log-normalized Sox9 expression. Kernel bandwidth and ridge heights can vary.",
    ),
    (
        "SCP-GroupHeatmap-1",
        "Group expression",
        "The two panels share 13 genes. Within each one, group means are standardized per gene.",
    ),
    (
        "scop-GroupHeatmap-1",
        "Group expression",
        "Category order follows first occurrence in the scop object. Each annotation has its own key.",
    ),
    (
        "SCP-FeatureHeatmap-1",
        "Single-cell expression",
        "Python recomputes markers and samples cells within each type. The marker list and individual columns may differ.",
    ),
    (
        "scop-FeatureHeatmap-1",
        "Split single-cell expression",
        "Independent phase blocks use two tracks. Genes and selected cells were recomputed, so individual tiles differ.",
    ),
    (
        "scop-CellCorHeatmap-1",
        "Cell-type similarity",
        "Cosine similarity uses mean log-normalized profiles over 2,000 Scanpy variable genes. Feature selection can differ.",
    ),
    (
        "SCP-FeatureCorPlot-1",
        "Pairwise expression",
        "The upper triangle shows Pearson coefficients. Lower panels show exploratory cell-level fits with unadjusted p values.",
    ),
]


def source(name):
    project, method, _ = name.split("-")
    host = "mengxu98" if project == "scop" else "zhanghao-njmu"
    return project, f"https://{host}.github.io/{project}/reference/{method}.html"


def compare(original, rendered, output):
    with PdfPages(output) as pdf:
        for i, (name, title, note) in enumerate(PANELS, 1):
            ref, url = source(name)
            fig = plt.figure(figsize=(14, 6.7))
            fig.text(0.035, 0.925, title, weight="bold", fontsize=20, color="#19314A")
            fig.text(
                0.965,
                0.93,
                f"{i:02}  /  {len(PANELS):02}",
                ha="right",
                fontsize=11,
                color="#52647A",
            )
            for j, (folder, heading) in enumerate(
                [
                    (original, ref + "   /   Published example"),
                    (rendered, "CellScope   /   Python"),
                ]
            ):
                left = 0.035 + j * 0.48
                fig.text(left, 0.838, heading, fontsize=12, weight="bold", color="#197276")
                ax = fig.add_axes([left, 0.194, 0.45, 0.605])
                ax.imshow(plt.imread(folder / f"{name}.png"))
                ax.axis("off")
            fig.add_artist(
                Line2D(
                    [0.5, 0.5],
                    [0.19, 0.86],
                    transform=fig.transFigure,
                    color="#DCE2EA",
                    lw=0.8,
                )
            )
            fig.text(0.035, 0.11, note, fontsize=10.6, color="#203650")
            fig.text(
                0.035,
                0.047,
                "Source   /   " + url,
                fontsize=9.5,
                color="#466FA4",
                url=url,
            )
            fig.text(
                0.965,
                0.047,
                "Visual review   /   " + name,
                ha="right",
                fontsize=9.5,
                color="#52647A",
            )
            pdf.savefig(fig, dpi=128)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rendered", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.original, args.rendered, args.output)
