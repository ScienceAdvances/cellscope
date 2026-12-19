"""Chromosome heatmap for the infercnvpy workflow."""

import pandas as pd
from anndata import AnnData

from ._output import figures, finish_plot


def _save_chromosome_heatmap(adata, cnv, backend, folder, *, groupby, key_added):
    import matplotlib.pyplot as plt

    embedding = f"X_{key_added}"
    # Plot using only the CNV matrix and grouping labels so the expression
    # matrix, layers, and unrelated embeddings do not need to be copied.
    plot_obs = pd.DataFrame(index=adata.obs_names)
    plot_group = groupby or "all_cells"
    plot_obs[plot_group] = pd.Categorical(
        ["all"] * adata.n_obs if groupby is None else adata.obs[groupby]
    )
    plot_data = AnnData(obs=plot_obs, obsm={embedding: cnv}, uns={key_added: adata.uns[key_added]})
    plot = backend.pl.chromosome_heatmap(
        plot_data, groupby=plot_group, use_rep=key_added, show=False, save=False, dendrogram=False
    )

    try:
        finish_plot(plot, filename="chromosome_heatmap", outdir=folder)
    finally:
        for figure in figures(plot):
            plt.close(figure)
