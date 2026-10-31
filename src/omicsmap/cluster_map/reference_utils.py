"""Gene filtering and cluster-average expression for reference single-cell data."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

def filter_genes(adata, cell_count_cutoff=15, cell_percentage_cutoff2=0.05, nonz_mean_cutoff=1.12):
    """Select genes by detection frequency and mean expression in non-zero cells (no plotting).

    Parameters
    ----------
    adata
        AnnData with single-cell / nucleus data.
    cell_count_cutoff
        Genes detected in fewer than this many cells are excluded (unless rescued by percentage rule).
    cell_percentage_cutoff2
        Genes detected in at least this fraction of cells are included.
    nonz_mean_cutoff
        For genes between the two detection cutoffs, require mean expression in non-zero cells
        above this threshold (on the original count scale before log).

    Returns
    -------
    Index of selected ``var_names``.
    """
    adata.var['n_cells'] = np.array((adata.X > 0).sum(0)).flatten()
    adata.var['nonz_mean'] = np.array(adata.X.sum(0)).flatten() / adata.var['n_cells']
    cell_count_cutoff = np.log10(cell_count_cutoff)
    cell_count_cutoff2 = np.log10(adata.shape[0] * cell_percentage_cutoff2)
    nonz_mean_cutoff = np.log10(nonz_mean_cutoff)
    gene_selection = np.array(np.log10(adata.var['n_cells']) > cell_count_cutoff2) | np.array(np.log10(adata.var['n_cells']) > cell_count_cutoff) & np.array(np.log10(adata.var['nonz_mean']) > nonz_mean_cutoff)
    return adata.var_names[gene_selection]

def compute_cluster_averages(adata, labels, use_raw=True, layer=None):
    """
    Compute average expression of each gene in each cluster.

    Parameters
    ----------
    adata
        AnnData reference single-cell dataset
    labels
        Column name in ``adata.obs`` with cluster labels
    use_raw
        Use ``adata.raw.X`` when True and ``layer`` is None
    layer
        If set, use this layer instead of ``X`` / raw

    Returns
    -------
    pd.DataFrame
        Genes × clusters mean expression
    """
    if layer is not None:
        x = adata.layers[layer]
        var_names = adata.var_names
    elif not use_raw:
        x = adata.X
        var_names = adata.var_names
    else:
        if not adata.raw:
            raise ValueError('AnnData object has no raw data, change `use_raw=True, layer=None` or fix your object')
        x = adata.raw.X
        var_names = adata.raw.var_names
    if sum(adata.obs.columns == labels) != 1:
        raise ValueError('`labels` is absent in adata_ref.obs or not unique')
    all_clusters = np.unique(adata.obs[labels])
    averages_mat = np.zeros((1, x.shape[1]))
    for c in all_clusters:
        sparse_subset = csr_matrix(x[np.isin(adata.obs[labels], c), :])
        aver = sparse_subset.mean(0)
        averages_mat = np.concatenate((averages_mat, aver))
    averages_mat = averages_mat[1:, :].T
    averages_df = pd.DataFrame(data=averages_mat, index=var_names, columns=all_clusters)
    return averages_df
