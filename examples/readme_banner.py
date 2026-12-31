"""Render the CellScope README banner from the SCP pancreatic cell example."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from reference_gallery import read_example
from scipy.ndimage import gaussian_filter

BACKGROUND = "#061c30"
COLORS = {
    "Ductal": "#7daaff",
    "Ngn3 low EP": "#b2a0ff",
    "Ngn3 high EP": "#42c8f3",
    "Pre-endocrine": "#35d5c2",
    "Beta": "#68f1bd",
    "Alpha": "#ffa775",
    "Delta": "#ffdc80",
    "Epsilon": "#ff89ad",
}


def cell_mark(ax):
    """Draw a segmented cell membrane with a bright nucleus."""
    for start, stop, color in [(15, 128, "#60edd0"), (159, 273, "#8eb7ff"), (304, 344, "#ffae75")]:
        angle = np.deg2rad(np.linspace(start, stop, 100))
        ax.plot(
            99 + 37 * np.cos(angle),
            129 - 37 * np.sin(angle),
            color=color,
            lw=10.5,
            solid_capstyle="round",
        )
    ax.add_patch(Circle((95, 131), 15, color="white"))
    ax.add_patch(Circle((117, 115), 5, color="#60edd0"))


def banner(path, output):
    cells = read_example(path, "scp")
    coords = cells.obsm["X_umap"]
    labels = cells.obs["SubCellType"]
    if not labels.isin(COLORS).all() or not np.isfinite(coords).all():
        raise ValueError("Expected the annotated UMAP from the SCP pancreas example")

    fig = plt.figure(figsize=(12, 3), facecolor=BACKGROUND)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(300, 0))
    ax.set_axis_off()

    # Keep the aspect ratio and display the original positive y direction upward.
    center = (coords.min(0) + coords.max(0)) / 2
    scale = min(np.array([538, 254]) / np.ptp(coords, axis=0))
    x, y = ((coords - center) * [scale, -scale] + [892, 149]).T

    # Pad the density field so the contours continue smoothly past the crop.
    hist, ex, ey = np.histogram2d(x, y, bins=(700, 250), range=((-100, 1300), (-100, 400)))
    density = gaussian_filter(hist.T, sigma=13)
    density /= density.max()
    glow = LinearSegmentedColormap.from_list("cells", [BACKGROUND, "#0c4159", "#125468"])
    ax.imshow(np.sqrt(density), cmap=glow, origin="lower", extent=(-100, 1300, -100, 400))
    ax.contour(
        ex[:-1] + 1,
        ey[:-1] + 1,
        density,
        levels=np.geomspace(0.0002, 0.88, 17),
        colors="#4f9cad",
        alpha=0.37,
        linewidths=0.65,
    )

    # Shuffle reproducibly to avoid drawing entire subtypes on top of one another.
    order = np.random.default_rng(13).permutation(len(cells))
    colors = np.array([COLORS[label] for label in labels])[order]
    ax.scatter(x[order], y[order], s=26, c=colors, edgecolors=BACKGROUND, linewidths=0.5, zorder=3)
    cell_mark(ax)
    title = {"fontsize": 46, "weight": "bold", "va": "center", "family": "DejaVu Sans"}
    ax.text(161, 129, "Cell", color="white", **title)
    ax.text(295, 129, "Scope", color="#60edd0", **title)
    ax.text(
        57,
        211,
        "Single-cell transcriptomics in Python",
        fontsize=19.5,
        va="center",
        color="#d9eaf5",
        family="DejaVu Sans",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scp", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("docs/images/readme/banner.png"))
    args = parser.parse_args()
    banner(args.scp, args.out)
