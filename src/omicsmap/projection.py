"""Project matched single cells into space without changing feature names or scales.

The mapping is cells × spots; the generated modality is mapping.T @ single_cell.X.
No normalization or feature association is applied during projection. Supplying raw,
normalized or transformed single-cell values determines the output scale.
"""

from copy import deepcopy

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse


def binarize_cell_types(predictions):
    """Keep one maximum per spot; ties use the first column in input order."""
    values = predictions.to_numpy()
    if values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError("Cell type predictions must be finite with at least one column.")
    binary = np.zeros(values.shape, dtype=np.int64)
    binary[np.arange(len(values)), values.argmax(axis=1)] = 1
    return pd.DataFrame(binary, index=predictions.index, columns=predictions.columns)


def generate_spatial_modality(adata_sc, adata_map, adata_sp=None, layer=None):
    """Return spots × features, aligning single cells by unique observation names.

    adata_sc may contain more features than the reference used during mapping.
    Its cell names must exactly match the mapping cell names, in any order.
    layer selects a single-cell layer; None uses X. Optional adata_sp supplies
    spatial coordinates and metadata and must contain exactly the mapping spots.
    Inputs are never mutated and mapping weights are never renormalized.
    """
    if not adata_sc.obs_names.is_unique or not adata_map.obs_names.is_unique:
        raise ValueError("Single-cell and mapping observation names must be unique.")
    cells = adata_sc.obs_names.get_indexer(adata_map.obs_names)
    if len(cells) != adata_sc.n_obs or np.any(cells < 0):
        raise ValueError("Single-cell names must exactly match mapping observation names.")
    expression = adata_sc.X if layer is None else adata_sc.layers[layer]
    weights = adata_map.X
    if sparse.issparse(weights) and sparse.issparse(expression):
        values = (weights.T @ expression[cells]).tocsr()
    elif sparse.issparse(expression):
        values = np.asarray(weights.T @ expression[cells].toarray())
    else:
        values = weights.T @ np.asarray(expression)[cells]
    result = AnnData(X=values, obs=adata_map.var.copy(), var=adata_sc.var.copy())
    if adata_sp is not None:
        if not adata_sp.obs_names.is_unique or not adata_map.var_names.is_unique:
            raise ValueError("Spatial and mapping spot names must be unique.")
        spots = adata_sp.obs_names.get_indexer(adata_map.var_names)
        if adata_sp.n_obs != adata_map.n_vars or np.any(spots < 0):
            raise ValueError("Spatial names must exactly match mapping spot names.")
        spatial = adata_sp[spots].copy()
        result.obs = spatial.obs.copy()
        result.obsm = {key: deepcopy(value) for key, value in spatial.obsm.items()}
        result.obsp = {key: deepcopy(value) for key, value in spatial.obsp.items()}
        result.uns = deepcopy(adata_sp.uns)
    result.uns["projection"] = {"operation": "mapping.T @ single_cell", "layer": layer or "X"}
    return result
