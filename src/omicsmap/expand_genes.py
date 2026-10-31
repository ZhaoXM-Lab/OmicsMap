"""Expand protein–RNA training genes: all HVG + soft Link (all_hvg_w001).

Score: s = 0.6 * max(corr, 0) + 0.4 * I_PPI, range [0, 1].
Strong if s >= 0.1, else weak_weight=0.001. All HVGs still enter training.
"""
import logging
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
MIN_SCORE = 0.1
WEAK_WEIGHT = 0.001
PPI_WEIGHT = 0.4
COEXPR_WEIGHT = 0.6
TOP_K_PER_PANEL = 100

def _to_dense(X):
    if sp.issparse(X):
        return X.toarray()
    return np.asarray(X, dtype=np.float32)

def _zscore_cols(X):
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (X - mu) / sd

def _ppi_adj(ppi_path, gene_universe):
    ppi = pd.read_csv(ppi_path, usecols=['from', 'to'])
    uni = set(gene_universe)
    ppi = ppi[ppi['from'].isin(uni) & ppi['to'].isin(uni)]
    adj = {}
    for (a, b) in zip(ppi['from'], ppi['to']):
        if a == b:
            continue
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj

def _corr(adata_rna, genes):
    genes = [g for g in genes if g in adata_rna.var_names]
    X = _zscore_cols(_to_dense(adata_rna[:, genes].X))
    n = X.shape[0]
    corr = X.T @ X / max(n - 1, 1)
    return (corr, genes)

def select_all_hvg_links(panel_genes, hvg_genes, adata_rna, ppi_path):
    """Each HVG links to at least one panel protein (strong score or weak_weight)."""
    panel_all = [g for g in panel_genes if g in adata_rna.var_names]
    if not panel_all:
        panel_all = list(panel_genes)[:1]
    hvg = [g for g in hvg_genes if g in adata_rna.var_names]
    hvg_set = set(hvg)
    panel_set = set(panel_all)
    adj = _ppi_adj(ppi_path, hvg_set.union(panel_all))
    (corr, corr_genes) = _corr(adata_rna, list(hvg_set.union(panel_all)))
    g2i = {g: i for (i, g) in enumerate(corr_genes)}
    panel_ppi_nbrs = {pg: adj.get(pg, set()) & hvg_set for pg in panel_all}
    gene_to_proteins = {}
    n_strong = n_weak = 0
    for g in hvg:
        if g in panel_set:
            gene_to_proteins[g] = [(g, 1.0)]
            n_strong += 1
            continue
        gi = g2i.get(g)
        (best_pg, best_s) = (panel_all[0], -1.0)
        for pg in panel_all:
            pg_i = g2i.get(pg)
            co = 0.0
            if gi is not None and pg_i is not None:
                co = float(corr[gi, pg_i])
            s = COEXPR_WEIGHT * max(co, 0.0) + PPI_WEIGHT * (1.0 if g in panel_ppi_nbrs[pg] else 0.0)
            if s > best_s:
                (best_s, best_pg) = (s, pg)
        if best_s >= MIN_SCORE:
            (w, n_strong) = (best_s, n_strong + 1)
        else:
            (w, n_weak) = (WEAK_WEIGHT, n_weak + 1)
        gene_to_proteins[g] = [(best_pg, w)]
    protein_assoc = {pg: [] for pg in panel_all}
    for (g, links) in gene_to_proteins.items():
        for (pg, w) in links:
            if pg in protein_assoc:
                protein_assoc[pg].append((g, w))
    for pg in panel_all:
        scored = [(g, w) for (g, w) in protein_assoc[pg] if w >= MIN_SCORE]
        scored.sort(key=lambda x: -x[1])
        protein_assoc[pg] = scored[:TOP_K_PER_PANEL]
    (expanded, seen) = ([], set())
    for g in panel_all:
        if g not in seen:
            expanded.append(g)
            seen.add(g)
    extra = []
    for g in hvg:
        if g not in seen:
            extra.append(g)
            seen.add(g)
    expanded.extend(extra)
    meta = {'protein_assoc': protein_assoc, 'gene_to_proteins': gene_to_proteins, 'n_panel': len(panel_all), 'n_extra': len(extra), 'n_total': len(expanded), 'n_strong': n_strong, 'n_weak': n_weak, 'weak_weight': WEAK_WEIGHT, 'min_score': MIN_SCORE}
    logging.getLogger(__name__).debug('%s', f"  [expand] panel={meta['n_panel']} extra={meta['n_extra']} strong={n_strong} weak={n_weak}")
    return (expanded, meta)

def apply_rnaSP_expand(adata_sc, adata_sp, ppi_path):
    """SC RNA expanded to HVG; SP protein imputed onto those genes; square Link."""
    panel = list(adata_sp.var_names.intersection(adata_sc.var_names))
    if 'highly_variable' not in adata_sc.var.columns or len(panel) == 0:
        return None
    hvg = adata_sc.var_names[adata_sc.var['highly_variable'].astype(bool)].tolist()
    if len(hvg) == 0:
        return None
    (expanded, meta) = select_all_hvg_links(panel, hvg, adata_sc, ppi_path)
    expanded = [g for g in expanded if g in adata_sc.var_names]
    panel = [g for g in panel if g in expanded]
    if len(panel) == 0 or len(expanded) == 0:
        return None
    g2i = {g: i for (i, g) in enumerate(expanded)}
    G = len(expanded)
    A = np.zeros((G, G), dtype=np.float32)
    panel_set = set(panel)
    protein_assoc = meta['protein_assoc']
    gene_to_proteins = meta['gene_to_proteins']
    for (j, tg) in enumerate(expanded):
        A[g2i[tg], j] = 1.0
        if tg in panel_set:
            for (g, w) in protein_assoc.get(tg, []):
                if g in g2i:
                    A[g2i[g], j] = max(A[g2i[g], j], w)
        else:
            for (pg, w) in gene_to_proteins.get(tg, []):
                if pg in g2i:
                    A[g2i[pg], j] = max(A[g2i[pg], j], 0.5 * w)
        s = A[:, j].sum()
        if s > 0:
            A[:, j] /= s
    association_prior = pd.DataFrame(A, index=expanded, columns=expanded)
    X_panel = _to_dense(adata_sp.X)
    p2i = {g: i for (i, g) in enumerate(adata_sp.var_names)}
    X = np.zeros((adata_sp.n_obs, G), dtype=np.float32)
    for (j, g) in enumerate(expanded):
        if g in panel_set and g in p2i:
            X[:, j] = X_panel[:, p2i[g]]
        else:
            links = gene_to_proteins.get(g, [])
            wsum = sum((w for (_, w) in links))
            if wsum <= 0:
                continue
            for (pg, w) in links:
                if pg in p2i:
                    X[:, j] += w / wsum * X_panel[:, p2i[pg]]
    adata_sp_m = AnnData(X=X, obs=adata_sp.obs.copy(), var=pd.DataFrame(index=expanded))
    adata_sp_m.obsm = adata_sp.obsm.copy()
    adata_sp_m.obsp = adata_sp.obsp.copy()
    adata_sp_m.uns['training_genes'] = np.array(expanded)
    adata_sc_m = adata_sc[:, expanded].copy()
    adata_sc_m.var['Gene'] = adata_sc_m.var_names
    return (adata_sp_m, adata_sc_m, association_prior)

def apply_adtST_expand(adata_sc, adata_sp, ppi_path):
    """SC stays ADT panel; SP keeps ST HVGs; Link is (n_ADT x n_HVG)."""
    panel = list(adata_sc.var_names)
    if 'highly_variable' not in adata_sp.var.columns or len(panel) == 0:
        return None
    hvg = adata_sp.var_names[adata_sp.var['highly_variable'].astype(bool)].tolist()
    if len(hvg) == 0:
        return None
    (expanded, meta) = select_all_hvg_links(panel, hvg, adata_sp, ppi_path)
    genes = [g for g in expanded if g in adata_sp.var_names]
    panel = [g for g in panel if g in adata_sc.var_names]
    if len(panel) == 0 or len(genes) == 0:
        return None
    p2i = {g: i for (i, g) in enumerate(panel)}
    A = np.zeros((len(panel), len(genes)), dtype=np.float32)
    gene_to_proteins = meta['gene_to_proteins']
    for (j, tg) in enumerate(genes):
        if tg in p2i:
            A[p2i[tg], j] = max(A[p2i[tg], j], 1.0)
        for (pg, w) in gene_to_proteins.get(tg, []):
            if pg in p2i:
                A[p2i[pg], j] = max(A[p2i[pg], j], float(w))
        col = A[:, j]
        if col.sum() <= 0:
            A[0, j] = WEAK_WEIGHT
            col = A[:, j]
        A[:, j] = col / col.sum()
    association_prior = pd.DataFrame(A, index=panel, columns=genes)
    adata_sc_m = adata_sc[:, panel].copy()
    adata_sc_m.var['Gene'] = adata_sc_m.var_names
    adata_sp_m = adata_sp[:, genes].copy()
    adata_sp_m.uns['training_genes'] = np.array(genes)
    return (adata_sp_m, adata_sc_m, association_prior)
