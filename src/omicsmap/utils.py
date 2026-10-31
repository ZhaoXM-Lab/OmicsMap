"""Encode cell types and project cell annotations onto spatial observations."""

import logging

import pandas as pd


def one_hot_encoding(l, keep_aggregate=False):
    """
    Given a sequence, returns a DataFrame with a column for each unique value in the sequence and a one-hot-encoding.

    Args:
        l (sequence): List to be transformed.
        keep_aggregate (bool): Optional. If True, the output includes an additional column for the original list. Default is False.

    Returns:
        A DataFrame with a column for each unique value in the sequence and a one-hot-encoding, and an additional
        column with the input list if 'keep_aggregate' is True.
        The number of rows are equal to len(l).
    """
    df_enriched = pd.DataFrame({'cl': l})
    for i in l.unique():
        df_enriched[i] = list(map(int, df_enriched['cl'] == i))
    if not keep_aggregate:
        del df_enriched['cl']
    return df_enriched


def project_cell_annotations(
    adata_map,
    adata_sp,
    annotation='cell_type',
    threshold=0.5,
    expected_cells=None,
):
    """
    Transfer `annotation` from single cell data onto space. 

    Args:
        adata_map (AnnData): cell-by-spot AnnData returned by `train` function.
        adata_sp (AnnData): spatial data used to save the mapping result.
        annotation (str): Optional. Cell annotations matrix with shape (number_cells, number_annotations). Default is 'cell_type'.
        threshold (float): Optional. Valid for using with adata_map.obs['F_out'] from 'constrained' mode mapping. 
        Cell's probability below this threshold will be dropped. Default is 0.5.
    Returns:
        None.
        Update spatial Anndata by creating `obsm` `omicsmap_ct_pred` field with a dataframe with spatial prediction for each annotation (number_spots, number_annotations) 
    """
    df = one_hot_encoding(adata_map.obs[annotation])
    if 'F_out' in adata_map.obs.keys():
        df_ct_prob = adata_map[adata_map.obs['F_out'] > threshold]
    df_ct_prob = adata_map.X.T @ df
    df_ct_prob.index = adata_map.var.index
    df_ct_prob = df_ct_prob.reindex(adata_sp.obs_names)
    if df_ct_prob.isna().any().any():
        raise ValueError("Mapping spots must match spatial observation names.")
    if expected_cells is None:
        expected_cells = adata_map.uns.get("expected_cells")
    if expected_cells == 1:
        from .projection import binarize_cell_types
        df_ct_prob = binarize_cell_types(df_ct_prob)
    adata_sp.obsm['omicsmap_ct_pred'] = df_ct_prob
    logging.info(f'spatial prediction dataframe is saved in `obsm` `omicsmap_ct_pred` of the spatial AnnData.')
