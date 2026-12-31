"""Matplotlib views for existing analysis tables. Never rerun a model."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .._core import modality
from ._output import finish_plot
from ._style import clean, panels
from ._style import palette as colors_for


def _finish(axes, table, opts):
    for axis in axes:
        axis.cellscope_table = table
    return finish_plot(axes[0] if len(axes) == 1 else axes, **opts)


def annotation_review(data, review, *, basis="X_umap", mod="gex", ax=None, **output):
    """Locate uncertain and marker-discordant cells and show within-cluster label fractions."""
    a = modality(data, mod)
    if not review.index.is_unique or not a.obs_names.isin(review.index).all():
        raise ValueError("Supply one review row per cell")
    review = review.loc[a.obs_names]
    left, right = panels(2, ax=ax, size=(5.1, 4))
    xy = np.asarray(a.obsm[basis])[:, :2]
    status = np.select(
        [review.conflict, review.uncertain], ["Conflict", "Uncertain"], default="Other"
    )
    for key, color in [("Other", "#B4C4D4"), ("Uncertain", "#FDBF6F"), ("Conflict", "#D70440")]:
        idx = status == key
        left.scatter(
            *xy[idx].T, s=7, c=color, lw=0, label=f"{key} ({idx.sum()})", rasterized=len(xy) > 5000
        )
    left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        frameon=False,
        ncol=3,
        fontsize=8,
        handletextpad=0,
    )
    left.set_title("Marker and score review", weight="bold", fontsize=11)
    left.set_axis_off()
    freq = pd.crosstab(review.cluster, review.review_label, normalize="index")
    im = right.imshow(freq, aspect="auto", vmin=0, vmax=1, cmap="Blues")
    right.set_xticks(range(len(freq.columns)), freq.columns, rotation=45, ha="right")
    right.set_yticks(range(len(freq)), freq.index)
    right.set_ylabel("Cluster")
    right.set_title("Reviewed labels", weight="bold", fontsize=11)
    right.figure.colorbar(im, ax=right, label="Fraction", shrink=0.7)
    return _finish([left, right], review, output)


def resolution_stability(stats, *, ax=None, **output):
    """Show resampling agreement and the full graph cluster count at each resolution."""
    axis = panels(1, ax=ax)[0]
    t = stats.sort_values("resolution")
    axis.vlines(t.resolution, t.min_ari, t.mean_ari, color="#9BB9D1", lw=2)
    axis.plot(t.resolution, t.mean_ari, "o-", color="#1772B4", label="Mean")
    axis.scatter(t.resolution, t.min_ari, marker="_", s=80, c="#ED5736", label="Minimum")
    axis.set_xticks(t.resolution, [f"{r:g}\n({n})" for r, n in zip(t.resolution, t.n_clusters)])
    axis.set(
        xlabel="Resolution (clusters)",
        ylabel="Adjusted Rand index",
        ylim=(min(0, t.min_ari.min() - 0.04), 1.04),
    )
    axis.legend(frameon=False, loc="lower left")
    return _finish([clean(axis, "Leiden stability")], t, output)


def integration_metrics(metrics, *, ax=None, palette="scop", **output):
    """Compare mixing and label preservation by class. Missing fractions are omitted."""
    axes = panels(2, ax=ax, size=(4.2, 3.6))
    colors = colors_for(metrics.representation.unique(), palette)
    for axis, key, title in zip(
        axes, ["cross_batch", "same_label"], ["Cross-batch neighbors", "Same-label neighbors"]
    ):
        wide = metrics.pivot(index="label", columns="representation", values=key)
        y = np.arange(len(wide))
        axis.hlines(y, wide.min(axis=1), wide.max(axis=1), color="#B7C7D1")
        for rep, c in colors.items():
            axis.scatter(wide[rep], y, color=c, s=45, ec="white", lw=0.6, label=rep, zorder=3)
        counts = metrics.groupby("label", observed=True).n_batches.first()
        axis.set_yticks(y, [f"{label} ({counts[label]})" for label in wide.index])
        if key == "cross_batch":
            axis.set_ylabel("Label (batches)")
        axis.set(xlim=(-0.035, 1.035), xlabel="Mean fraction")
        clean(axis, title)
    if "confounded" in metrics and metrics.confounded.any():
        axes[0].set_title(
            "Cross-batch neighbors\nCondition confounded with batch", color="#B73A24", fontsize=10
        )
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    return _finish(axes, metrics, output)


def fate_map(
    data, *, key="fate", basis="X_umap", states=None, ncols=2, mod="gex", ax=None, **output
):
    """Plot named fate probabilities with a shared 0–1 scale on an existing embedding."""
    a = modality(data, mod)
    table = a.obsm[key]
    if not isinstance(table, pd.DataFrame):
        raise TypeError("Expected a labeled probability DataFrame")
    if states is not None:
        table = table.loc[:, [states] if isinstance(states, str) else states]
    if (
        table.empty
        or not table.columns.is_unique
        or not np.isfinite(table).all().all()
        or not ((table >= 0) & (table <= 1)).all().all()
    ):
        raise ValueError("Expected finite probabilities in [0, 1]")
    axes = panels(table.shape[1], ncols=ncols, ax=ax, size=(3.6, 3.25))
    xy = np.asarray(a.obsm[basis])[:, :2]
    for axis, state in zip(axes, table):
        v = table[state].to_numpy()
        idx = np.argsort(v)
        artist = axis.scatter(
            *xy[idx].T,
            c=v[idx],
            vmin=0,
            vmax=1,
            cmap="Spectral_r",
            s=8,
            lw=0,
            rasterized=len(v) > 5000,
        )
        axis.set_axis_off()
        axis.set_title(str(state), fontsize=11, weight="bold")
    axes[-1].figure.colorbar(artist, ax=axes, shrink=0.65, label="Fate probability")
    return _finish(axes, table, output)


def effect_dotplot(table, *, top_n=20, ax=None, **output):
    """Dot matrix of gene effects or pathway NES. Missing tests are grey crosses."""
    if top_n < 1 or table.empty:
        raise ValueError("Use a positive top_n and a nonempty table")
    order = (
        table.adjusted.where(table.tested)
        .groupby(table.feature, observed=True)
        .min()
        .sort_values()
        .head(top_n)
        .index
    )
    t = table.loc[table.feature.isin(order)]
    groups = pd.Index(t.group.unique())
    x = groups.get_indexer(t.group)
    y = order.get_indexer(t.feature)
    axis = panels(
        1, ax=ax, size=(max(5, len(groups) * 0.58 + 2), max(3.5, len(order) * 0.32 + 1.6))
    )[0]
    ok = t.tested.to_numpy(bool)
    bound = t.effect[ok].abs().max() if ok.any() else 1
    bound = bound or 1
    size = 15 + 26 * (-np.log10(t.adjusted[ok].clip(lower=1e-6)))
    im = axis.scatter(
        x[ok],
        y[ok],
        s=size,
        c=t.effect[ok],
        cmap="RdBu_r",
        vmin=-bound,
        vmax=bound,
        edgecolors=np.where(t.hit[ok], "#192E40", "none"),
        lw=0.85,
    )
    axis.scatter(x[~ok], y[~ok], marker="x", color=".65", s=18)
    axis.set_xticks(range(len(groups)), groups, rotation=45, ha="right")
    axis.set_yticks(range(len(order)), order)
    axis.set(xlim=(-0.5, len(groups) - 0.5), ylim=(len(order) - 0.5, -0.5))
    axis.grid(color=".92", lw=0.6)
    axis.set_axisbelow(True)
    bar = axis.figure.colorbar(im, ax=axis, shrink=0.55, pad=0.04)
    bar.set_label(table.attrs.get("effect", "Effect"))
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            mfc=".65",
            mec="none",
            ms=np.sqrt(15 + 26 * k),
            label=f"{10.0 ** (-k):g}",
        )
        for k in [0, 2, 6]
    ]
    axis.legend(
        handles=handles,
        frameon=False,
        title="Adjusted P",
        loc="lower center",
        ncol=3,
        columnspacing=0.8,
        handletextpad=0.3,
        fontsize=8,
        bbox_to_anchor=(0.5, 1.08),
    )
    clean(axis, "Outlined hits  ·  × untested")
    return _finish([axis], t, output)


def abundance(table, *, ax=None, **output):
    """Draw Milo spatial FDR or scCODA posterior decisions with distinct legends."""
    axis = panels(1, ax=ax, size=(5, 4))[0]
    if "spatial_fdr" in table:
        t = table.sort_values("significant")
        hit = t.significant
        axis.scatter(t.x, t.y, s=16, c=np.where(t.tested, "#D8E0E8", "#888888"), lw=0)
        if hit.any():
            b = t.effect[hit].abs().max() or 1
            im = axis.scatter(
                t.x[hit],
                t.y[hit],
                s=20 + 90 * t["size"][hit] / max(1, t["size"].max()),
                c=t.effect[hit],
                vmin=-b,
                vmax=b,
                cmap="RdBu_r",
                lw=0.3,
                ec=".3",
            )
            axis.figure.colorbar(im, ax=axis, shrink=0.6, label="logFC")
        axis.set_axis_off()
        axis.set_title("Milo  ·  spatial FDR hits")
    else:
        t = table.sort_values("effect")
        y = np.arange(len(t))
        axis.axvline(0, color=".7", ls="--", lw=0.8)
        axis.hlines(y, 0, t.effect, color="#9AB1BF")
        axis.scatter(t.effect, y, facecolors=np.where(t.credible, "#1772B4", "white"), ec="#1772B4")
        axis.set_yticks(y, t.index)
        axis.set_xlabel(table.attrs.get("effect", "Effect"))
        clean(axis, "scCODA  ·  filled points are credible")
    return _finish([axis], t, output)


def interaction_network(
    table,
    *,
    source="source",
    target="target",
    weight="recurrence",
    top_n=16,
    palette="scop",
    ax=None,
    **output,
):
    """Draw a directed two-column network. Width encodes positive edge weight."""
    if top_n < 1 or table[[source, target]].isna().any().any():
        raise ValueError("Use labeled edges and a positive top_n")
    valid = table.dropna(subset=[weight])
    if not np.isfinite(valid[weight]).all() or (valid[weight] < 0).any():
        raise ValueError("Use nonnegative edge weights")
    t = (
        valid.groupby([source, target], observed=True, as_index=False)[weight]
        .sum()
        .nlargest(top_n, weight)
    )
    t = t.loc[t[weight] > 0]
    if t.empty:
        raise ValueError("No positive edges")
    left, right = (list(t[k].unique()) for k in (source, target))
    axis = panels(1, ax=ax, size=(5.6, max(3.6, 0.32 * max(len(left), len(right)) + 1)))[0]
    colors = colors_for(left + right, palette)

    def positions(keys):
        return dict(zip(keys, np.linspace(0.93, 0.07, len(keys)) if len(keys) > 1 else [0.5]))

    u, v = positions(left), positions(right)
    for f, to, w in t[[source, target, weight]].itertuples(index=False, name=None):
        axis.annotate(
            "",
            xy=(0.8, v[to]),
            xytext=(0.2, u[f]),
            arrowprops={
                "arrowstyle": "-|>",
                "color": colors[f],
                "lw": 0.6 + 3.5 * w / t[weight].max(),
                "alpha": 0.65,
                "shrinkA": 6,
                "shrinkB": 6,
            },
        )
    for x, pos, dx, ha in [(0.2, u, -0.035, "right"), (0.8, v, 0.035, "left")]:
        for k, y in pos.items():
            axis.scatter(x, y, c=colors[k], s=80, zorder=3)
            axis.text(x + dx, y, str(k), ha=ha, va="center", fontsize=9)
    axis.set(xlim=(0, 1), ylim=(0, 1), title=f"{source} → {target}  ·  summed {weight}")
    axis.set_axis_off()
    return _finish([axis], t, output)


def trajectory_modules(trends, modules, *, palette="scop", ncols=3, ax=None, **output):
    """Show standardized fitted genes and the mean trajectory of each assigned module."""
    if modules.branch.nunique() != 1 or modules.feature.duplicated().any():
        raise ValueError("Supply a single branch with one module assignment per gene")
    branch = modules.branch.iloc[0]
    table = trends.loc[trends.branch == branch]
    x = table.pivot(index="feature", columns="pseudotime", values="fitted").sort_index(axis=1)
    selected = modules.loc[modules.module != "Unassigned"].set_index("feature")
    x = x.loc[selected.index]
    z = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0)
    if z.empty or not np.isfinite(z).all().all():
        raise ValueError("Supply complete, variable fitted trends for assigned genes")
    labels = sorted(selected.module.unique(), key=lambda s: int(s[1:]))
    colors = colors_for(labels, palette)
    axes = panels(len(labels), ncols=ncols, size=(3.4, 3), ax=ax)
    limit = np.abs(z.to_numpy()).max() * 1.05
    for i, (axis, label) in enumerate(zip(axes, labels)):
        rows = z.loc[selected.module.eq(label)]
        axis.axhline(0, lw=0.7, color="0.8", ls="--")
        axis.plot(rows.columns, rows.T, color=colors[label], alpha=0.28, lw=1)
        axis.plot(rows.columns, rows.mean(), color=colors[label], lw=2.5)
        axis.set(xlabel="Pseudotime", ylim=(-limit, limit))
        if i % ncols == 0:
            axis.set_ylabel("Fitted expression (z-score)")
        clean(axis, f"{branch}  ·  {label} ({len(rows)} genes)")
    return _finish(axes, z.assign(module=selected.module), output)
