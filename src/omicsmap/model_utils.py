"""Mapping orchestration with uniform spot density. Input matrices, optional cell balancing, spot
batching and result assembly retain the original calculation order.
"""

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import logging
from torch.nn.functional import softmax
from scipy.sparse import csc_matrix
from scipy.sparse import csr_matrix
from . import optimizer as mo
from . import utils as ut
from . import spatial_compute as sw
import subprocess
logging.getLogger().setLevel(logging.INFO)

def pp_adatas(adata_sc, adata_sp, genes=None, gene_to_lowercase=True):
    """
    Pre-process AnnDatas so that they can be mapped. Specifically:
    - Remove genes that all entries are zero
    - Find the intersection between adata_sc, adata_sp and given marker gene list, save the intersected markers in two adatas
    - Calculate density priors and save it with adata_sp
    - Calculate spatial neighborhood parameters for neighborhood extensions

    Args:
        adata_sc (AnnData): single cell data
        adata_sp (AnnData): spatial expression data
        genes (List): Optional. List of genes to use. If `None`, all genes are used.
    
    Returns:
        update adata_sc by creating `uns` `training_genes` `overlap_genes` fields 
        update adata_sp by creating `uns` `training_genes` `overlap_genes` fields and creating `obs` `uniform_density` field
    """
    sc.pp.filter_genes(adata_sc, min_cells=1)
    sc.pp.filter_genes(adata_sp, min_cells=1)
    if genes is None:
        genes = adata_sc.var.index
    if gene_to_lowercase:
        adata_sc.var.index = [g.lower() for g in adata_sc.var.index]
        adata_sp.var.index = [g.lower() for g in adata_sp.var.index]
        genes = list((g.lower() for g in genes))
    adata_sc.var_names_make_unique()
    adata_sp.var_names_make_unique()
    genes = list(set(genes) & set(adata_sc.var.index) & set(adata_sp.var.index))
    genes_train = genes
    adata_sc.uns['training_genes'] = genes_train
    adata_sp.uns['training_genes'] = genes_train
    logging.info('{} training genes are saved in `uns``training_genes` of both single cell and spatial Anndatas.'.format(len(genes_train)))
    overlap_genes = np.sort(list(set(adata_sc.var.index) & set(adata_sp.var.index))).tolist()
    adata_sc.uns['overlap_genes'] = overlap_genes
    adata_sp.uns['overlap_genes'] = overlap_genes
    logging.info('{} overlapped genes are saved in `uns``overlap_genes` of both single cell and spatial Anndatas.'.format(len(overlap_genes)))
    adata_sp.obs['uniform_density'] = np.ones(adata_sp.X.shape[0]) / adata_sp.X.shape[0]
    logging.info(f'uniform based density prior is calculated and saved in `obs``uniform_density` of the spatial Anndata.')
    if 'spatial' in adata_sp.obsm:
        logging.info(f'Spatial neighborhood matrices for the neighborhood extensions are calculated and saved in `obsp``spatial_connectivities` and `spatial_distances` of the spatial Anndata.')
        import squidpy as sq
        sq.gr.spatial_neighbors(adata_sp, set_diag=False)

def adata_to_cluster_expression(adata, cluster_label, scale=True, add_density=True):
    """
    Convert an AnnData to a new AnnData with cluster expressions. Clusters are based on `cluster_label` in `adata.obs`.  The returned AnnData has an observation for each cluster, with the cluster-level expression equals to the average expression for that cluster.
    All annotations in `adata.obs` except `cluster_label` are discarded in the returned AnnData.
    
    Args:
        adata (AnnData): single cell data
        cluster_label (String): field in `adata.obs` used for aggregating values
        scale (bool): Optional. Whether weight input single cell by # of cells in cluster. Default is True.
        add_density (bool): Optional. If True, the normalized number of cells in each cluster is added to the returned AnnData as obs.cluster_density. Default is True.

    Returns:
        AnnData: aggregated single cell data

    """
    try:
        value_counts = adata.obs[cluster_label].value_counts(normalize=True)
    except KeyError as e:
        raise ValueError('Provided label must belong to adata.obs.')
    unique_labels = value_counts.index
    new_obs = pd.DataFrame({cluster_label: unique_labels})
    adata_ret = sc.AnnData(obs=new_obs, var=adata.var, uns=adata.uns)
    X_new = np.empty((len(unique_labels), adata.shape[1]))
    for (index, l) in enumerate(unique_labels):
        if not scale:
            X_new[index] = adata[adata.obs[cluster_label] == l].X.mean(axis=0)
        else:
            X_new[index] = adata[adata.obs[cluster_label] == l].X.sum(axis=0)
    adata_ret.X = X_new
    if add_density:
        adata_ret.obs['cluster_density'] = adata_ret.obs[cluster_label].map(lambda i: value_counts[i])
    return adata_ret

def _balance_single_cell_by_prior(
    SC,
    adata_sc,
    cluster_label,
    ct_names,
    prior_ct,
    mean_cell_per_spot,
    random_state,
):
    """
    Balance single-cell data according to a spot-level cell type prior.

    Given a soft prior over cell type proportions per spot (`prior_ct`) and an
    average number of cells per spot (`mean_cell_per_spot`), this function
    computes target cell counts per cell type and resamples single cells to
    match these targets.

    Args:
        SC (ndarray): single-cell feature matrix, shape (n_cells, n_features).
        adata_sc (AnnData): single-cell AnnData.
        cluster_label (str): column in `adata_sc.obs` encoding cell types.
        ct_names (list): ordered list of cell type names.
        prior_ct (ndarray): spot × celltype prior, each row sums to 1.
        mean_cell_per_spot (float): average number of cells per spot.
        random_state (int or None): random seed.

    Returns:
        SC_sampled (ndarray): resampled single-cell features, shape (n_sampled, n_features).
        sampled_cell_to_original (ndarray): indices mapping sampled cells to original cells.
        ct_encode_sampled (ndarray): one-hot encoding of sampled cell types, shape (n_sampled, n_celltypes).
    """
    (n_cells, n_features) = SC.shape
    (n_spots, n_celltypes) = prior_ct.shape
    rng = np.random.default_rng(random_state)
    target_counts = (prior_ct * mean_cell_per_spot).sum(axis=0)
    target_counts = np.round(target_counts).astype(np.int64)
    target_counts = np.maximum(target_counts, 0)
    ct_labels = adata_sc.obs[cluster_label].values
    sample_indices = []
    for k in range(n_celltypes):
        ct_name = ct_names[k]
        mask = ct_labels == ct_name
        indices_k = np.where(mask)[0]
        n_need = int(target_counts[k])
        if n_need <= 0 or len(indices_k) == 0:
            continue
        n_avail = len(indices_k)
        if n_need <= n_avail:
            chosen = rng.choice(indices_k, size=n_need, replace=False)
        else:
            chosen = indices_k.copy()
            extra = n_need - n_avail
            if extra > 0:
                chosen_extra = rng.choice(indices_k, size=extra, replace=True)
                chosen = np.concatenate([chosen, chosen_extra])
        sample_indices.extend(chosen.tolist())
    sample_indices = np.array(sample_indices, dtype=np.int64)
    n_sampled = len(sample_indices)
    SC_sampled = SC[sample_indices]
    ct_encode_full = ut.one_hot_encoding(adata_sc.obs[cluster_label])
    ct_encode_full = ct_encode_full.loc[:, ct_names]
    ct_encode_sampled = ct_encode_full.iloc[sample_indices].values.astype('float32')
    return (SC_sampled, sample_indices, ct_encode_sampled)

def _collapse_mapping_to_original_cells(
    mapping_sampled,
    sampled_cell_to_original,
    n_original_cells,
    n_spots,
):
    """
    Collapse a sampled mapping matrix back to the original cell dimension.

    Args:
        mapping_sampled (ndarray): sampled mapping, shape (n_sampled, n_spots).
        sampled_cell_to_original (ndarray): length-n_sampled indices of original cells.
        n_original_cells (int): number of original cells.
        n_spots (int): number of spatial spots.

    Returns:
        ndarray: mapping matrix aggregated to original cells, shape (n_original_cells, n_spots).
    """
    M_original = np.zeros((n_original_cells, n_spots), dtype=mapping_sampled.dtype)
    for j in range(mapping_sampled.shape[0]):
        i = sampled_cell_to_original[j]
        M_original[i, :] += mapping_sampled[j, :]
    return M_original

def map_cells_to_space(
    adata_sc,
    adata_sp,
    association_prior,
    cluster_label=None,
    device='cpu',
    learning_rate=0.4,
    learning_rate_A=None,
    num_epochs=2000,
    lambda_d=0,
    Lambda_feat_cos=1,
    Lambda_spot_cos=0,
    lambda_r=0,
    lambda_l1=0,
    lambda_l2=None,
    lambda_moran=None,
    random_state=None,
    verbose=True,
    density_prior='uniform',
    prior_df=None,
    lambda_prior=0.5,
    prior_loss='kl',
    mean_cell_per_spot=None,
    cell_type_balance=False,
    gene_kernel=None,
    lambda_A_entropy=0.0,
    M_noise_sigma_max=0.0,
    prior_smooth_alpha_max=0.0,
    update_A_each=None,
    M_steps=1,
    A_steps=1,
    association_init=0.9,
    n_batch=1,
    sc_modality=None,
    expected_cells=None,
):
    """
    Cross-modality mapping (cells mode only) using OmicsMap:

        SP ≈ Map * SC * Link * PPI

    where
      - SP   : spot × gene (spatial expression, from `adata_sp.X`)
      - Map  : spot × cell (learned mapping matrix)
      - SC   : cell × feature (single-cell omics, from `adata_sc.X`)
      - Link : feature × gene (feature–gene link matrix, constrained by `association_prior`)
      - PPI  : gene × gene (optional fixed gene–gene kernel).

    Assumptions:
      - adata_sc.X: cell × feature
      - adata_sp.X: spot × gene
      - association_prior: feature × gene (0/1). If passed as DataFrame, columns should be gene names.

    When n_batch > 1, spots are randomly split into n_batch subsets; each subset is trained
    separately to reduce GPU memory (fewer spots per batch). Link is warm-started from the
    previous batch. Final mapping is merged by placing each batch's result at the
    corresponding spot indices and renormalizing each cell's distribution over spots.
    """
    if Lambda_feat_cos == 0:
        raise ValueError('Lambda_feat_cos cannot be 0.')
    from .defaults import mapping_defaults
    sc_modality = sc_modality or adata_sc.uns.get("omicsmap_sc_modality", "rna")
    defaults = mapping_defaults(sc_modality)
    learning_rate_A = defaults["learning_rate_A"] if learning_rate_A is None else learning_rate_A
    update_A_each = defaults["update_A_each"] if update_A_each is None else update_A_each
    lambda_l2 = defaults["lambda_l2"] if lambda_l2 is None else lambda_l2
    lambda_moran = defaults["lambda_moran"] if lambda_moran is None else lambda_moran
    if density_prior != "uniform":
        raise ValueError("density_prior must be 'uniform'.")
    if lambda_d == 0 or lambda_d is None:
        lambda_d = 1
    training_genes = adata_sp.uns['training_genes']
    logging.info('Allocate tensors for mapping.')
    if isinstance(adata_sc.X, (csc_matrix, csr_matrix)):
        SC = np.array(adata_sc.X.toarray(), dtype='float32')
    elif isinstance(adata_sc.X, np.ndarray):
        SC = np.array(adata_sc.X, dtype='float32')
    else:
        raise NotImplementedError(f'AnnData adata_sc.X has unrecognized type: {type(adata_sc.X)}')
    SC_original = SC.copy()
    if isinstance(adata_sp.X, (csc_matrix, csr_matrix)):
        SP = np.array(adata_sp[:, training_genes].X.toarray(), dtype='float32')
    elif isinstance(adata_sp.X, np.ndarray):
        SP = np.array(adata_sp[:, training_genes].X, dtype='float32')
    else:
        raise NotImplementedError(f'AnnData adata_sp.X has unrecognized type: {type(adata_sp.X)}')
    if not SP.any(axis=0).all():
        raise ValueError('Genes with all zero values detected in spatial data. Run `pp_adatas()`.')
    if isinstance(association_prior, pd.DataFrame):
        missing = set(training_genes) - set(association_prior.columns)
        if missing:
            raise ValueError(f'association_prior DataFrame missing genes: {list(sorted(missing))[:10]} ...')
        association_prior_train = association_prior.loc[:, training_genes].to_numpy(dtype='float32')
    else:
        if isinstance(association_prior, (csc_matrix, csr_matrix)):
            association_prior_train = np.array(association_prior.toarray(), dtype='float32')
        else:
            association_prior_train = np.array(association_prior, dtype='float32')
        if association_prior_train.shape[1] != len(training_genes):
            raise ValueError(f'association_prior gene dimension {association_prior_train.shape[1]} != #training_genes {len(training_genes)}. If your association_prior covers more genes, pass it as a DataFrame with gene columns so it can be subset.')
    if association_prior_train.shape[0] != SC.shape[1]:
        raise ValueError(f'association_prior feature dimension {association_prior_train.shape[0]} != #features in adata_sc.X {SC.shape[1]}')
    d_str = "uniform"
    d = np.ones(adata_sp.n_obs) / adata_sp.n_obs
    device = torch.device(device)
    print_each = 100 if verbose else None
    spatial_weights = None
    ct_encode = None
    ct_onehot_df = None
    need_ct_encode = prior_df is not None and (lambda_prior is not None and float(lambda_prior) > 0 or cell_type_balance)
    if need_ct_encode:
        if cluster_label is None or cluster_label not in adata_sc.obs.keys():
            raise ValueError('cluster_label must be specified when using celltype-related constraints (prior_df or cell_type_balance).')
        ct_onehot_df = ut.one_hot_encoding(adata_sc.obs[cluster_label])
        ct_encode = ct_onehot_df.values
    prior_ct = None
    prior_ct_for_mapper = None
    ct_names = None
    if prior_df is not None and (lambda_prior is not None and float(lambda_prior) > 0 or cell_type_balance):
        if not isinstance(prior_df, pd.DataFrame):
            raise ValueError('prior_df must be a pandas DataFrame with rows=spots and cols=cell types.')
        if prior_df.index.isnull().any():
            raise ValueError('prior_df index (spots) contains null values.')
        prior_aligned = prior_df.reindex(index=adata_sp.obs_names)
        if prior_aligned.isnull().all(axis=None):
            raise ValueError('prior_df spot index does not match adata_sp.obs_names (all rows became NaN after reindex).')
        prior_aligned = prior_aligned.fillna(0.0)
        if ct_onehot_df is None:
            raise ValueError('Internal error: ct_onehot_df is None but prior_df is provided.')
        ct_names = list(ct_onehot_df.columns)
        missing_ct = set(prior_aligned.columns) - set(ct_names)
        if missing_ct:
            raise ValueError(f'prior_df contains cell types not found in adata_sc.obs[{cluster_label}]: {list(sorted(missing_ct))[:10]} ...')
        prior_aligned = prior_aligned.loc[:, ct_names].astype('float32')
        prior_mat = prior_aligned.to_numpy(dtype='float32')
        row_sums = prior_mat.sum(axis=1, keepdims=True)
        zero_rows = row_sums.squeeze() == 0
        if np.any(zero_rows):
            prior_mat[zero_rows, :] = 1.0
            row_sums = prior_mat.sum(axis=1, keepdims=True)
        prior_ct = prior_mat / row_sums
        prior_ct_for_mapper = prior_ct if lambda_prior is not None and float(lambda_prior) > 0 else None
    n_original_cells = SC.shape[0]
    sampled_cell_to_original = None
    use_balance = prior_ct is not None and cell_type_balance
    if use_balance:
        if mean_cell_per_spot is None:
            mean_cell_per_spot = 10.0
            logging.info(f'cell_type_balance=True but mean_cell_per_spot not set, using default {mean_cell_per_spot}.')
        if cluster_label is None or cluster_label not in adata_sc.obs.keys():
            raise ValueError('cluster_label must be specified when cell_type_balance=True.')
        (SC, sampled_cell_to_original, ct_encode) = _balance_single_cell_by_prior(SC=SC, adata_sc=adata_sc, cluster_label=cluster_label, ct_names=ct_names, prior_ct=prior_ct, mean_cell_per_spot=float(mean_cell_per_spot), random_state=random_state)
        logging.info(f'Cell type balance: resampled to {SC.shape[0]} cells (original {n_original_cells}) by prior_ct * mean_cell_per_spot.')
    gene_kernel_train = None
    if gene_kernel is not None:
        if isinstance(gene_kernel, pd.DataFrame):
            missing_idx = set(training_genes) - set(gene_kernel.index)
            missing_col = set(training_genes) - set(gene_kernel.columns)
            if missing_idx or missing_col:
                raise ValueError(f'gene_kernel DataFrame must contain all training_genes in both index and columns; missing in index: {list(sorted(missing_idx))[:10]}..., missing in columns: {list(sorted(missing_col))[:10]}...')
            gene_kernel_sub = gene_kernel.loc[training_genes, training_genes].astype('float32')
            gene_kernel_train = gene_kernel_sub.to_numpy(dtype='float32')
        else:
            gene_kernel_np = np.array(gene_kernel, dtype='float32')
            if gene_kernel_np.shape[0] != gene_kernel_np.shape[1]:
                raise ValueError(f'gene_kernel must be square, got {gene_kernel_np.shape}')
            if gene_kernel_np.shape[0] != len(training_genes):
                raise ValueError(f'gene_kernel dimension {gene_kernel_np.shape[0]} != #training_genes {len(training_genes)}. If your kernel is defined on a larger gene set, pass it as a DataFrame with gene index/columns so it can be subset to training_genes.')
            gene_kernel_train = gene_kernel_np
    if lambda_moran > 0:
        spatial_weights = sw.spatial_weights(adata_sp, standardized=True, self_inclusion=False)
    hyperparameters = {'lambda_d': lambda_d, 'Lambda_feat_cos': Lambda_feat_cos, 'Lambda_spot_cos': Lambda_spot_cos, 'lambda_r': lambda_r, 'lambda_l1': lambda_l1, 'lambda_l2': lambda_l2, 'lambda_moran': lambda_moran, 'spatial_weights': spatial_weights, 'association_init': association_init, 'ct_encode': ct_encode, 'prior_ct': prior_ct_for_mapper, 'lambda_prior': lambda_prior, 'prior_loss': prior_loss, 'lambda_A_entropy': lambda_A_entropy, 'PPI_kernel': gene_kernel_train, 'M_noise_sigma_max': M_noise_sigma_max, 'prior_smooth_alpha_max': prior_smooth_alpha_max}
    logging.info(f'Begin OmicsMap training with {len(training_genes)} genes and {d_str} density_prior.')
    n_spots = SP.shape[0]
    n_batch = int(n_batch)
    if n_batch < 1:
        raise ValueError('n_batch must be >= 1.')
    if n_batch > n_spots:
        raise ValueError(f'n_batch ({n_batch}) cannot exceed number of spots ({n_spots}).')
    if n_batch == 1:
        mapper = mo.Mapper(SC=SC, SP=SP, association_prior=association_prior_train, d=d, device=device, random_state=random_state, **hyperparameters)
        (mapping_matrix, training_history) = mapper.train(learning_rate=learning_rate, learning_rate_A=learning_rate_A, num_epochs=num_epochs, print_each=print_each, update_A_each=update_A_each, M_steps=M_steps, A_steps=A_steps)
    else:
        rng = np.random.default_rng(random_state)
        spot_perm = rng.permutation(n_spots)
        splits = np.array_split(spot_perm, n_batch)
        list_mapping = []
        link_logits_next = None
        training_history = None
        for (b, idx_b) in enumerate(splits):
            idx_b = np.asarray(idx_b)
            SP_b = SP[idx_b]
            d_b = None
            if d is not None:
                d_b = np.asarray(d)[idx_b].astype(np.float64)
                d_b = d_b / d_b.sum()
            prior_ct_b = None
            if hyperparameters.get('prior_ct') is not None:
                prior_ct_b = np.asarray(hyperparameters['prior_ct'])[idx_b].astype(np.float32)
            spatial_weights_b = None
            if hyperparameters.get('spatial_weights') is not None:
                W = np.asarray(hyperparameters['spatial_weights'])
                spatial_weights_b = W[np.ix_(idx_b, idx_b)].astype(np.float32)
            hyperparameters_b = {**hyperparameters, 'prior_ct': prior_ct_b, 'spatial_weights': spatial_weights_b}
            if link_logits_next is not None:
                hyperparameters_b['association_logits_init'] = link_logits_next
            mapper_b = mo.Mapper(SC=SC, SP=SP_b, association_prior=association_prior_train, d=d_b, device=device, random_state=random_state, **hyperparameters_b)
            (mapping_b, history_b) = mapper_b.train(learning_rate=learning_rate, learning_rate_A=learning_rate_A, num_epochs=num_epochs, print_each=print_each, update_A_each=update_A_each, M_steps=M_steps, A_steps=A_steps)
            list_mapping.append((idx_b, mapping_b))
            link_logits_next = mapper_b.association_logits.detach().cpu().numpy()
            training_history = history_b
            logging.info(f'Batch {b + 1}/{n_batch} done ({len(idx_b)} spots).')
            del mapper_b
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        n_cells = SC.shape[0]
        mapping_matrix = np.zeros((n_cells, n_spots), dtype=np.float64)
        for (idx_b, mapping_b) in list_mapping:
            mapping_matrix[:, idx_b] = mapping_b
        row_sums = mapping_matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums <= 0] = 1.0
        mapping_matrix = (mapping_matrix / row_sums).astype(np.float32)

        class _LinkOnlyMapper:
            pass
        mapper = _LinkOnlyMapper()
        mapper.association_logits = torch.tensor(link_logits_next, dtype=torch.float32)
        mapper.association_prior = torch.tensor(association_prior_train, dtype=torch.float32)
    if sampled_cell_to_original is not None:
        n_spots = mapping_matrix.shape[1]
        mapping_matrix = _collapse_mapping_to_original_cells(mapping_matrix, sampled_cell_to_original, n_original_cells, n_spots)
        logging.info('Collapsed mapping matrix back to original cell dimension (cells, spots).')
    logging.info('Saving results..')
    adata_map = sc.AnnData(X=mapping_matrix, obs=adata_sc.obs.copy(), var=adata_sp[:, training_genes].obs.copy())
    with torch.no_grad():
        association_logits_full = mapper.association_logits.clone()
        association_logits_full[mapper.association_prior == 0] = float('-inf')
        association_weights = softmax(association_logits_full, dim=0)
        association_weights = (association_weights * mapper.association_prior).cpu().numpy()
    if expected_cells is not None:
        adata_map.uns['expected_cells'] = expected_cells
    adata_map.uns['sc_modality'] = sc_modality
    adata_map.uns['association_weights'] = association_weights
    adata_map.uns['association_prior'] = association_prior_train
    adata_map.uns['training_genes'] = list(training_genes)
    adata_map.uns['training_history'] = training_history
    if gene_kernel_train is not None:
        adata_map.uns['PPI_kernel'] = gene_kernel_train
    SP_predicted = adata_map.X.T @ SC_original @ association_weights
    if gene_kernel_train is not None:
        SP_predicted = SP_predicted @ gene_kernel_train
    cos_sims = []
    for (v1, v2) in zip(SP.T, SP_predicted.T):
        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
        cos_sims.append(v1 @ v2 / denom)
    df_cs = pd.DataFrame(cos_sims, training_genes, columns=['train_score']).sort_values(by='train_score', ascending=False)
    adata_map.uns['train_genes_df'] = df_cs
    return adata_map

def pick_gpu_by_nvidia_smi():
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True).strip().splitlines()
        best = max(((int(line.split(',')[1]), int(line.split(',')[0])) for line in out))[1]
        logging.getLogger(__name__).debug('%s %s', 'using:', f'cuda:{best}')
        return f'cuda:{best}'
    except Exception:
        logging.getLogger(__name__).debug('%s', 'no gpu found, using: cpu')
        return 'cpu'
