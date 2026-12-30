"""Coordinate axes shared by embedding plots."""

from math import isfinite

from matplotlib.ticker import AutoLocator


def validate_axes(axis_origin, axis_length):
    """Check geometry before creating a figure, including multicolor panels."""
    try:
        x, y = axis_origin
        valid = (
            all(isfinite(v) for v in (x, y, axis_length))
            and 0 < axis_length < 1
            and 0 <= x < 1 - axis_length
            and 0 <= y < 1 - axis_length
        )
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("axis_origin and axis_length must keep the arrows inside each panel")


def embedding_axes(
    ax,
    frameon,
    axis_origin,
    axis_length,
    dim1label,
    dim2label,
    *,
    fontsize=8,
    linewidth=0.8,
    label_pad=5,
    arrow_scale=8,
):
    """Draw labels and arrows in axes fractions without changing data limits."""
    if dim1label is None:
        dim1label = ax.get_xlabel()
    if dim2label is None:
        dim2label = ax.get_ylabel()
    if frameon:
        ax.set_axis_on()
        # Scanpy clears the tick positions, even when the frame is visible.
        for dim in (ax.xaxis, ax.yaxis):
            if not len(dim.get_majorticklocs()):
                dim.set_major_locator(AutoLocator())
        ax.set_xlabel(dim1label)
        ax.set_ylabel(dim2label)
        return

    ax.set_axis_off()
    x, y = axis_origin
    props = {"arrowstyle": "->", "color": "black", "lw": linewidth, "shrinkA": 0, "shrinkB": 0}
    if arrow_scale is not None:
        props["mutation_scale"] = arrow_scale
    for tip in ((x + axis_length, y), (x, y + axis_length)):
        ax.annotate(
            "",
            xy=tip,
            xytext=(x, y),
            xycoords="axes fraction",
            textcoords="axes fraction",
            arrowprops=props,
        )
    ax.annotate(
        dim1label,
        xy=(x + axis_length / 2, y),
        xycoords="axes fraction",
        xytext=(0, -label_pad),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=fontsize,
    )
    ax.annotate(
        dim2label,
        xy=(x, y + axis_length / 2),
        xycoords="axes fraction",
        xytext=(-label_pad, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        rotation=90,
        fontsize=fontsize,
    )
