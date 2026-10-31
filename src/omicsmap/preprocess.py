"""Modality preprocessing, feature associations and optional interaction kernels. RNA uses
normalization and logarithms, protein uses CLR, and ATAC uses TF-IDF with optional latent
smoothing. Only uniform spot density is prepared.
"""
import logging

import scanpy as sc
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
import anndata as ad

def clr_normalize(adata, inplace=True):
    """Normalize count vector for each cell, i.e. for each row of .X"""
    import numpy as np
    import scipy
    if scipy.sparse.issparse(adata.X):
        adata.X = adata.X.toarray()

    def seurat_clr(x):
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x))
        return np.log1p(x / exp)
    if not inplace:
        adata = adata.copy()
    adata.X = np.apply_along_axis(seurat_clr, 1, adata.X.A if scipy.sparse.issparse(adata.X) else np.array(adata.X))
    return adata

def build_gene_kernel_from_ppi_and_st(
    adata_sp,
    ppi_csv_path,
    top_k=50,
    min_corr=0.0,
    norm='sym',
    self_loop=True,
    self_loop_scale=3.0,
    use_abs_corr=False,
    dtype=np.float32,
):
    """
    Build dense gene×gene matrix (G×G) from:
      - undirected PPI edges (from/to)
      - ST co-expression on those edges (computed from adata_sp.X)
      - top-K neighbors per gene
      - add strong self-loop
      - optional normalization to suppress hubs

    Returns
    -------
    W : np.ndarray (G, G), dtype float32
    genes : list[str] (order matches adata_sp.var_names)
    """
    genes = adata_sp.var_names.to_list()
    g2i = {g: i for (i, g) in enumerate(genes)}
    G = len(genes)
    X = adata_sp.X
    if sp.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    X_mean = X.mean(axis=0, keepdims=True)
    X_std = X.std(axis=0, keepdims=True)
    X_std[X_std == 0] = 1.0
    Xz = (X - X_mean) / X_std
    ppi = pd.read_csv(ppi_csv_path, usecols=['from', 'to'])
    ppi = ppi[ppi['from'].isin(g2i) & ppi['to'].isin(g2i)].copy()
    u = ppi['from'].map(g2i).to_numpy()
    v = ppi['to'].map(g2i).to_numpy()
    a = np.minimum(u, v)
    b = np.maximum(u, v)
    pairs = np.stack([a, b], axis=1)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs = np.unique(pairs, axis=0)
    if pairs.shape[0] == 0:
        W = np.zeros((G, G), dtype=dtype)
        if self_loop:
            np.fill_diagonal(W, 1.0)
        W = W.astype(dtype, copy=False)
        W_df = pd.DataFrame(W, index=genes, columns=genes)
        return W_df
    u = pairs[:, 0]
    v = pairs[:, 1]
    corr = (Xz[:, u] * Xz[:, v]).mean(axis=0)
    if use_abs_corr:
        w = np.abs(corr)
        keep = w > min_corr
    else:
        w = corr
        keep = w > min_corr
    u = u[keep]
    v = v[keep]
    w = w[keep].astype(np.float32)
    W = np.zeros((G, G), dtype=dtype)
    if len(w) == 0:
        if self_loop:
            np.fill_diagonal(W, 1.0)
        W = W.astype(dtype, copy=False)
        W_df = pd.DataFrame(W, index=genes, columns=genes)
        return W_df
    df = pd.DataFrame({'u': u, 'v': v, 'w': w})
    df2 = df.rename(columns={'u': 'v', 'v': 'u'})
    df = pd.concat([df, df2], ignore_index=True)
    df = df.sort_values('w', ascending=False).groupby('u', as_index=False).head(top_k)
    uu = df['u'].to_numpy()
    vv = df['v'].to_numpy()
    ww = df['w'].to_numpy().astype(np.float32)
    for i in range(len(ww)):
        if ww[i] > W[uu[i], vv[i]]:
            W[uu[i], vv[i]] = ww[i]
    W = np.maximum(W, W.T)
    if self_loop:
        row_max = W.max(axis=1)
        base = np.where(row_max > 0, row_max * self_loop_scale, 1.0).astype(np.float32)
        np.fill_diagonal(W, base)
    if norm is None:
        W = W.astype(dtype, copy=False)
        W_df = pd.DataFrame(W, index=genes, columns=genes)
        return W_df
    if norm == 'col':
        col_sum = W.sum(axis=0, keepdims=True)
        col_sum[col_sum == 0] = 1.0
        W = W / col_sum
    elif norm == 'sym':
        deg = W.sum(axis=1)
        deg[deg == 0] = 1.0
        inv_sqrt = 1.0 / np.sqrt(deg)
        W = W * inv_sqrt[:, None] * inv_sqrt[None, :]
    else:
        raise ValueError('norm must be one of: "sym", "col", None')
    W = W.astype(dtype, copy=False)
    W_df = pd.DataFrame(W, index=genes, columns=genes)
    return W_df

def tfidf_adata(adata):
    X = adata.X
    col_sum = np.array(X.sum(axis=0)).ravel()
    col_sum[col_sum == 0] = 1
    idf = X.shape[0] / col_sum
    if sp.issparse(X):
        X = X.tocsr()
        row_sum = np.array(X.sum(axis=1)).ravel()
        row_sum[row_sum == 0] = 1
        tf = X.multiply(1 / row_sum[:, None])
        X_tfidf = tf.multiply(idf)
        X_tfidf = X_tfidf.tocsr()
    else:
        row_sum = X.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1
        tf = X / row_sum
        X_tfidf = tf * idf
    return ad.AnnData(X=X_tfidf, obs=adata.obs.copy(), var=adata.var.copy(), obsm=adata.obsm.copy(), varm=adata.varm.copy(), uns=adata.uns.copy())

def smooth_sc_by_latent(
    adata_sc,
    alpha=0.5,
    n_neighbors=15,
    cell_type_key=None,
    use_rep='input_latent',
    mode='counts',
    kernel='rbf',
    sigma=0.5,
    tau=0.5,
    include_self=True,
):
    """
    X_smooth = (1-alpha)*X + alpha*W@X, where W is row-normalized kNN weight matrix.
    mode="binary": Convert X>0 to 0/1, then smooth to accessibility probabilities in [0,1].
    """
    if use_rep not in adata_sc.obsm:
        raise ValueError(f'{use_rep} not in adata_sc.obsm')
    X_latent = adata_sc.obsm[use_rep]
    X = adata_sc.X
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    if mode == 'binary':
        X_use = (X > 0).astype(np.float32)
    elif mode == 'counts':
        X_use = X.astype(np.float32)
    else:
        raise ValueError("mode must be 'counts' or 'binary'")
    n = adata_sc.n_obs
    (rows, cols, vals) = ([], [], [])

    def build_W_for_indices(idxs):
        Xg = X_latent[idxs]
        k = min(n_neighbors, len(idxs))
        nn = NearestNeighbors(n_neighbors=k, metric='cosine')
        nn.fit(Xg)
        (dists, nbrs) = nn.kneighbors(Xg)
        for (ii, gi) in enumerate(idxs):
            neigh_local = nbrs[ii]
            neigh_global = idxs[neigh_local]
            dist = dists[ii].astype(np.float32)
            if not include_self:
                mask = dist > 1e-12
                neigh_global = neigh_global[mask]
                dist = dist[mask]
                if len(neigh_global) == 0:
                    neigh_global = np.array([gi], dtype=np.int64)
                    dist = np.array([0.0], dtype=np.float32)
            if kernel == 'uniform':
                w = np.ones_like(dist, dtype=np.float32)
            elif kernel == 'rbf':
                w = np.exp(-dist ** 2 / max(1e-08, sigma ** 2)).astype(np.float32)
            elif kernel == 'softmax':
                sim = (1.0 - dist).astype(np.float32)
                w = np.exp(sim / max(1e-08, tau)).astype(np.float32)
            else:
                raise ValueError("kernel must be 'rbf', 'softmax', or 'uniform'")
            s = w.sum()
            if s == 0:
                w = np.ones_like(w, dtype=np.float32) / len(w)
            else:
                w = w / s
            rows.extend([gi] * len(neigh_global))
            cols.extend(neigh_global.tolist())
            vals.extend(w.tolist())
    if cell_type_key is None:
        build_W_for_indices(np.arange(n, dtype=np.int64))
    else:
        cts = adata_sc.obs[cell_type_key].astype(str).to_numpy()
        for ct in np.unique(cts):
            idxs = np.where(cts == ct)[0].astype(np.int64)
            build_W_for_indices(idxs)
    W = sp.csr_matrix((np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64))), shape=(n, n))
    X_smooth = (1 - alpha) * X_use + alpha * (W @ X_use)
    adata_sc = adata_sc.copy()
    adata_sc.X = X_smooth.tocsr()
    return adata_sc

def build_association_prior_from_peak_gene_mapping(
    adata_sc,
    training_genes,
    reference_gene_col='hvg_genes',
    gene_delimiters=(';', ',', '|'),
):
    """
    Build feature(peak)-gene mask matrix association_prior from adata_sc.var[reference_gene_col].

    Parameters
    ----------
    adata_sc : AnnData
        adata_sc.X is cell x peak
    training_genes : list[str]
        Gene list used for mapping (order matters)
    reference_gene_col : str
        Column in adata_sc.var that stores peak->gene mapping
    gene_delimiters : tuple[str]
        Delimiters to split string-based gene annotations

    Returns
    -------
    association_prior : pd.DataFrame
        shape = (n_peaks, n_genes)
        rows = peaks (adata_sc.var_names)
        cols = training_genes
        values ∈ {0,1}
    """
    peaks = adata_sc.var_names
    genes = list(training_genes)
    gene_to_idx = {g: j for (j, g) in enumerate(genes)}
    A = np.zeros((len(peaks), len(genes)), dtype=np.float32)
    for (i, val) in enumerate(adata_sc.var[reference_gene_col]):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        if isinstance(val, str):
            genes_i = [val]
            for d in gene_delimiters:
                if d in val:
                    genes_i = [g.strip() for g in val.split(d)]
                    break
        elif isinstance(val, (list, tuple, set)):
            genes_i = list(val)
        else:
            genes_i = [str(val)]
        for g in genes_i:
            if g in gene_to_idx:
                A[i, gene_to_idx[g]] = 1.0
    col_counts = A.sum(axis=0)
    nonzero = col_counts > 0
    A[:, nonzero] = A[:, nonzero] / col_counts[nonzero]
    association_prior = pd.DataFrame(A, index=peaks, columns=genes)
    return association_prior

def data_preprocess(
    adata_sp,
    adata_sc,
    sc_modality,
    sp_modality,
    gene_list=None,
    PPI_path=None,
    gtf_path=None,
    reference_gene_col='Gene',
    expand_genes=None,
):
    """
    input: 
    - adata_sp
    - adata_sc
    - optional: gene list,PPI,gtf

    output:
    - adata_sp:processed spatial data
    - adata_sc:processed single cell data
    - gene list: gene used for mapping
    - featrue gene Link
    - PPI_kernel

    data_type = atac:
    - need gtf_path to get the hvg_related genes
    data_type = protein:
    - need 
    expand_genes:
    - None (default): auto-on for rnaSP / adtST when PPI_path is given
    - True / False: force on/off (ignored unless RNA↔protein)
    """
    protein_rna = (sc_modality, sp_modality) in {('rna', 'protein'), ('protein', 'rna')}
    if expand_genes is None:
        do_expand = protein_rna and PPI_path is not None
    else:
        do_expand = bool(expand_genes) and protein_rna and (PPI_path is not None)
    adata_sp = adata_sp.copy()
    adata_sc = adata_sc.copy()
    adata_sp.var_names_make_unique()
    adata_sc.var_names_make_unique()
    sc.pp.filter_genes(adata_sc, min_cells=5)
    sc.pp.filter_genes(adata_sp, min_cells=5)
    adata_sp.var['MT_gene'] = [gene.startswith('MT-') or gene.startswith('mt-') for gene in adata_sp.var_names]
    adata_sp = adata_sp[:, ~adata_sp.var['MT_gene'].values]
    adata_sp.obs['uniform_density'] = np.ones(adata_sp.X.shape[0]) / adata_sp.X.shape[0]
    if sp_modality == 'rna':
        sc.pp.normalize_total(adata_sp, target_sum=10000.0)
        sc.pp.log1p(adata_sp)
        sc.pp.highly_variable_genes(adata_sp, n_top_genes=3000, flavor='seurat')
    elif sp_modality == 'protein':
        adata_sp = clr_normalize(adata_sp)
        adata_sp.var['highly_variable'] = True
    if sc_modality == 'atac' and gtf_path is not None:
        from . import hvg_related_peak
        adata_sp = adata_sp[:, adata_sp.var.highly_variable]
        adata_sc = hvg_related_peak.mark_hvg_related_peaks(rna=adata_sp, atac=adata_sc, gtf_path=gtf_path, hvg_col='highly_variable', hvg_file=None, use_var_names=False, peak_col=None, gtf_gene_name_col='gene_name', gtf_gene_id_col='gene_id', tss_upstream=2000, gene_downstream=0)
        adata_sc = adata_sc[:, adata_sc.var['hvg_related'] == True]
    if sc_modality == 'atac':
        adata_sc = tfidf_adata(adata_sc)
        _gene_delimiters = (';', ',', '|')

        def _split_ref_genes(val):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return []
            if isinstance(val, (list, tuple, set)):
                return [str(g).strip() for g in val if str(g).strip()]
            s = str(val).strip()
            if not s or s.lower() == 'nan':
                return []
            for d in _gene_delimiters:
                if d in s:
                    return [g.strip() for g in s.split(d) if g.strip()]
            return [s]
        _mapped = [_split_ref_genes(v) for v in adata_sc.var[reference_gene_col]]
        sc_gene = sorted({g for genes in _mapped for g in genes})
        gene_list = adata_sp.var_names.intersection(sc_gene)
        _gene_set = set(gene_list)
        adata_sp = adata_sp[:, adata_sp.var_names.isin(gene_list)]
        _keep_peak = np.array([any((g in _gene_set for g in genes)) for genes in _mapped], dtype=bool)
        adata_sc = adata_sc[:, _keep_peak].copy()
    elif sc_modality == 'rna':
        sc.pp.normalize_total(adata_sc, target_sum=10000.0)
        sc.pp.log1p(adata_sc)
        n_hvg_sc = 3000
        sc.pp.highly_variable_genes(adata_sc, n_top_genes=n_hvg_sc)
    elif sc_modality == 'protein':
        adata_sc = clr_normalize(adata_sc)
        adata_sc.var['highly_variable'] = True
    association_prior = None
    if do_expand:
        from .expand_genes import apply_rnaSP_expand, apply_adtST_expand
        expanded = None
        if sc_modality == 'rna' and sp_modality == 'protein':
            expanded = apply_rnaSP_expand(adata_sc, adata_sp, PPI_path)
        elif sc_modality == 'protein' and sp_modality == 'rna':
            expanded = apply_adtST_expand(adata_sc, adata_sp, PPI_path)
        if expanded is not None:
            (adata_sp, adata_sc, association_prior) = expanded
    if association_prior is None:
        if sp_modality == 'protein' or sc_modality == 'protein':
            gene_list = adata_sp.var_names.intersection(adata_sc.var_names)
        elif sc_modality == 'rna' and sp_modality == 'rna':
            adata_sc = adata_sc[:, adata_sc.var.highly_variable]
            gene_list = adata_sc.var_names.intersection(adata_sp.var_names)
        if sc_modality != 'atac':
            adata_sp = adata_sp[:, adata_sp.var_names.isin(gene_list)]
            adata_sc = adata_sc[:, adata_sc.var_names.isin(gene_list)]
    adata_sp.uns['training_genes'] = adata_sp.var_names.values
    if PPI_path is not None:
        gene_kernel = build_gene_kernel_from_ppi_and_st(adata_sp=adata_sp, ppi_csv_path=PPI_path, top_k=15, min_corr=0.0, norm='sym', self_loop=True, self_loop_scale=3.0, use_abs_corr=False)
    else:
        gene_kernel = None
    if sc_modality == 'atac' and 'input_latent' in adata_sc.obsm:
        adata_sc = smooth_sc_by_latent(adata_sc, alpha=0.5, n_neighbors=15, cell_type_key='cell_type', use_rep='input_latent', mode='counts', kernel='rbf', sigma=0.5)
    if association_prior is None:
        association_prior = build_association_prior_from_peak_gene_mapping(adata_sc=adata_sc, training_genes=adata_sp.uns['training_genes'], reference_gene_col=reference_gene_col, gene_delimiters=(';', ',', '|'))
    logging.getLogger(__name__).debug('%s %s', 'adata_sp (n_spots,n_genes):', adata_sp.X.shape)
    logging.getLogger(__name__).debug('%s %s', 'adata_sc (n_cells,n_features):', adata_sc.X.shape)
    logging.getLogger(__name__).debug('%s %s', 'gene_kernel:', gene_kernel.shape if gene_kernel is not None else None)
    adata_sc.uns["omicsmap_sc_modality"] = sc_modality
    adata_sp.uns["omicsmap_sp_modality"] = sp_modality
    return (adata_sp, adata_sc, association_prior, gene_kernel)
