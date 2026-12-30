"""Shared, local plotting defaults. Never register maps or change global rcParams."""

import colorsys
from collections.abc import Mapping

import numpy as np
import pandas as pd

# Saturated accents first, followed by lighter partners for larger panels.
_INK = (
    "#287D88",
    "#CC5949",
    "#536FB2",
    "#E39D33",
    "#8660A6",
    "#58954F",
    "#D06F9C",
    "#825742",
    "#58BCC0",
    "#F39778",
    "#93A5DF",
    "#F2CE73",
    "#BA9BCD",
    "#A3CB80",
    "#EEA5BA",
    "#BC956F",
)
_SCOP = ("#1772B4", "#0AA344", "#F9BD10", "#F97D1C", "#ED5736", "#D70440", "#5976BA", "#8076A3")
_SCP = (
    "#A6CEE3",
    "#1F78B4",
    "#B2DF8A",
    "#33A02C",
    "#FDBF6F",
    "#FF7F00",
    "#FB9A99",
    "#E31A1C",
    "#CAB2D6",
    "#6A3D9A",
    "#FFFF99",
    "#B15928",
)
EXPRESSION = "Spectral_r"
DIVERGING = "RdBu_r"
MUTED = "#CBD3DB"


def levels(series):
    if isinstance(series.dtype, pd.CategoricalDtype):
        return list(series.cat.categories)
    return sorted(series.dropna().unique(), key=str)


def palette(categories, name=None):
    """Return a reusable category-to-color mapping in the supplied order.

    Use 'scp', 'scop', 'cellscope', a Matplotlib palette such as 'Paired', a list or a mapping.
    Pass all categories once, then reuse this mapping across independent subsets.
    """
    from matplotlib import colormaps
    from matplotlib.colors import to_hex, to_rgba

    keys = list(dict.fromkeys(categories))
    n = len(keys)
    if isinstance(name, Mapping):
        missing = [k for k in keys if k not in name]
        if missing:
            raise ValueError(f"Missing colors for {missing}")
        colors = [name[k] for k in keys]
    elif name is None or isinstance(name, str) and name in {"scp", "scop", "cellscope"}:
        colors = list({"scp": _SCP, "scop": _SCOP}.get(name, _INK))
        for i in range(n - len(colors)):
            colors.append(
                to_hex(colorsys.hsv_to_rgb((i * 0.618034 + 0.13) % 1, 0.64, 0.65 + 0.22 * (i % 2)))
            )
    elif isinstance(name, str):
        cmap = colormaps[name]
        if hasattr(cmap, "colors") and cmap.N <= 32:
            colors = cmap.colors
        else:
            colors = [to_hex(cmap(v)) for v in np.linspace(0.05, 0.95, n)]
    else:
        colors = list(name)
    if len(colors) < n:
        raise ValueError(f"Provide at least {n} colors for the selected categories")
    result = dict(zip(keys, colors))
    for color in result.values():
        to_rgba(color)
    return result


def obs_colors(adata, key, spec=None):
    series = adata.obs[key]
    if spec is None and isinstance(series.dtype, pd.CategoricalDtype):
        spec = adata.uns.get(f"{key}_colors")
    keys = levels(series)
    if isinstance(spec, Mapping):
        observed = set(series.dropna())
        keys = [k for k in keys if k in observed]
    return palette(keys, spec)


def scanpy_defaults(adata, color, options):
    """Supply a categorical cycle only when no stored or explicit palette applies."""
    keys = [color] if isinstance(color, str) else [] if color is None else list(color)
    if "cmap" not in options and "color_map" not in options:
        options["cmap"] = EXPRESSION
    use_default = "palette" not in options and not any(f"{k}_colors" in adata.uns for k in keys)
    explicit = isinstance(options.get("palette"), str) and options["palette"] in {
        "cellscope",
        "scp",
        "scop",
    }
    cycle = options.pop("palette") if explicit else None
    if keys and (use_default or explicit):
        n = max(
            (
                len(levels(adata.obs[k]))
                for k in keys
                if k in adata.obs and not pd.api.types.is_numeric_dtype(adata.obs[k])
            ),
            default=0,
        )
        if n:
            options["palette"] = list(palette(range(n), cycle).values())


def panels(n, ncols=3, size=(4.1, 3.6), ax=None, **kwargs):
    import matplotlib.pyplot as plt

    if n < 1 or ncols < 1:
        raise ValueError("Expected at least one panel and a positive ncols")
    if ax is not None:
        axes = np.asarray(ax).reshape(-1).tolist()
        if len(axes) != n:
            raise ValueError(f"Supply exactly {n} axes")
        return axes
    cols = min(n, ncols)
    rows = (n + cols - 1) // cols
    _, axes = plt.subplots(
        rows,
        cols,
        figsize=(cols * size[0], rows * size[1]),
        layout="constrained",
        squeeze=False,
        **kwargs,
    )
    for extra in axes.flat[n:]:
        extra.remove()
    return list(axes.flat[:n])


def clean(ax, title=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#BAC4CE")
    ax.tick_params(colors="#34495A", labelsize=9, length=3)
    if title is not None:
        ax.set_title(str(title), fontsize=11, weight="bold", pad=9)
    return ax


def label_points(ax, points):
    """Move overlapping text in display space, preserving native annotations."""
    import matplotlib.patheffects as pe

    artists = []
    for x, y, label in points:
        annotation = ax.annotate(
            str(label),
            (x, y),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#213141",
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
        )
        artists.append(annotation)
    if artists:
        ax.figure.canvas.draw()
        seen = []
        for a in artists:
            box = a.get_window_extent().expanded(1.05, 1.1)
            for shift in range(1, 17):
                if not any(b.overlaps(box) for b in seen):
                    break
                a.set_position((0, 4 + (-1) ** shift * ((shift + 1) // 2) * 11))
                box = a.get_window_extent().expanded(1.05, 1.1)
            seen.append(box)
