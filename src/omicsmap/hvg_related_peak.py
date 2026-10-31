'OmicsMap hvg related peak utilities.'

import pandas as pd
"\nFunctions to mark HVG-related peaks in an ATAC h5ad by overlapping peaks with\n(TSS upstream window) ∪ (gene body + downstream window) for HVG genes from an RNA h5ad.\n\n- RNA and ATAC inputs are both .h5ad\n- HVGs can be taken from a boolean column in rna.var (e.g. 'highly_variable')\n  or from a text file (one gene per line), or from rna.var_names directly.\n- Gene coordinates are loaded from a GTF using pyranges.\n- Upstream is strand-aware (default 2,000 bp upstream of TSS).\n- Downstream window can also be added after gene body (default 0 bp).\n- Adds columns to atac.var:\n    * 'hvg_related' (bool)\n    * 'hvg_genes' (semicolon-separated list of overlapped HVG names)\n    * 'hvg_n' (int, number of matched HVGs)\n\nDependencies:\n    pip install anndata pandas numpy pyranges pyarrow\n"
import re
from typing import List, Optional
import numpy as np
import pyranges as pr

def _read_hvg_list(file_path: Optional[str]) -> Optional[List[str]]:
    if file_path is None:
        return None
    genes = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            g = line.strip()
            if g:
                genes.append(g)
    return genes

def _parse_peak_index(idx: pd.Index) -> pd.DataFrame:
    (chroms, starts, ends) = ([], [], [])
    pat = re.compile('^(?P<chr>[\\w\\-]+)[:_](?P<start>\\d+)[-_](?P<end>\\d+)$')
    for p in idx.astype(str):
        m = pat.match(p)
        if not m:
            raise ValueError(f'Unrecognized peak format: {p}')
        c = m.group('chr')
        if not str(c).startswith('chr'):
            c = 'chr' + str(c)
        chroms.append(c)
        starts.append(int(m.group('start')))
        ends.append(int(m.group('end')))
    return pd.DataFrame({'Chromosome': chroms, 'Start': starts, 'End': ends}, index=idx)

def _load_gene_pr_from_gtf(
    gtf: str,
    gene_names: List[str],
    gtf_gene_name_col: str,
    gtf_gene_id_col: str,
) -> pr.PyRanges:
    g = pr.read_gtf(gtf)
    if 'Feature' in g.columns:
        g = g[g.Feature == 'gene']
    df = g.df.copy()
    if not df['Chromosome'].astype(str).str.startswith('chr').all():
        df['Chromosome'] = df['Chromosome'].astype(str).apply(lambda x: x if x.startswith('chr') else 'chr' + x)
    name_col = gtf_gene_name_col if gtf_gene_name_col in df.columns else None
    id_col = gtf_gene_id_col if gtf_gene_id_col in df.columns else None
    if name_col is None and id_col is None:
        raise ValueError('GTF missing expected gene name/id columns.')
    if name_col and id_col:
        df['gene_label'] = df[name_col].fillna(df[id_col])
    elif name_col:
        df['gene_label'] = df[name_col]
    else:
        df['gene_label'] = df[id_col]
    mask = df['gene_label'].isin(gene_names)
    if id_col and mask.sum() < max(1, int(0.05 * len(gene_names))):
        mask = mask | df[id_col].isin(gene_names)
    df = df.loc[mask, ['Chromosome', 'Start', 'End', 'Strand', 'gene_label']].rename(columns={'gene_label': 'gene'})
    if df.empty:
        raise ValueError('No HVG genes from the provided list were found in the GTF.')
    return pr.PyRanges(df)

def _make_upstream_windows(genes: pr.PyRanges, upstream_bp: int) -> pr.PyRanges:
    df = genes.df.copy()
    tss = np.where(df['Strand'] == '+', df['Start'].values, df['End'].values)
    up_start = np.where(df['Strand'] == '+', tss - upstream_bp, tss)
    up_end = np.where(df['Strand'] == '+', tss, tss + upstream_bp)
    up_start = np.clip(up_start, 0, None)
    up_df = pd.DataFrame({'Chromosome': df['Chromosome'].values, 'Start': up_start.astype(int), 'End': up_end.astype(int), 'Strand': df['Strand'].values, 'gene': df['gene'].values})
    return pr.PyRanges(up_df)

def _extend_gene_bodies(genes: pr.PyRanges, downstream_bp: int) -> pr.PyRanges:
    df = genes.df.copy()
    plus = df['Strand'] == '+'
    minus = df['Strand'] == '-'
    df.loc[plus, 'End'] = df.loc[plus, 'End'] + downstream_bp
    df.loc[minus, 'Start'] = (df.loc[minus, 'Start'] - downstream_bp).clip(lower=0)
    return pr.PyRanges(df)

def _annotate_peaks_with_genes(
    peaks: pr.PyRanges,
    gene_bodies: pr.PyRanges,
    upstream: pr.PyRanges,
) -> pd.DataFrame:
    jb = peaks.join(gene_bodies)
    if len(jb) > 0:
        jb = jb.df
        jb['match_part'] = 'gene_body'
    else:
        jb = pd.DataFrame(columns=['Chromosome', 'Start', 'End', 'gene', 'match_part'])
    ju = peaks.join(upstream)
    if len(ju) > 0:
        ju = ju.df
        ju['match_part'] = 'tss_upstream'
    else:
        ju = pd.DataFrame(columns=['Chromosome', 'Start', 'End', 'gene', 'match_part'])
    hits = pd.concat([jb, ju], ignore_index=True)
    if hits.empty:
        return pd.DataFrame(columns=['peak_id', 'hvg_genes', 'hvg_n'])
    if 'peak_id' in hits.columns:
        hits = hits.drop(columns=['peak_id'])
    peaks_df = peaks.df.copy()
    hits = hits.merge(peaks_df[['Chromosome', 'Start', 'End', 'peak_id']], on=['Chromosome', 'Start', 'End'], how='left')
    agg = hits.groupby('peak_id')['gene'].apply(lambda s: sorted(set(map(str, s)))).reset_index()
    agg['hvg_n'] = agg['gene'].apply(len)
    agg['hvg_genes'] = agg['gene'].apply(lambda lst: ';'.join(lst))
    agg = agg.drop(columns=['gene'])
    return agg

def _ensure_chr_prefix(pr_obj: pr.PyRanges) -> pr.PyRanges:
    df = pr_obj.df.copy()
    df['Chromosome'] = df['Chromosome'].astype(str).apply(lambda x: x if x.startswith('chr') else 'chr' + x)
    return pr.PyRanges(df)

def mark_hvg_related_peaks(
    rna,
    atac,
    gtf_path: str,
    hvg_col: str='highly_variable',
    hvg_file: Optional[str]=None,
    use_var_names: bool=False,
    peak_col: Optional[str]=None,
    gtf_gene_name_col: str='gene_name',
    gtf_gene_id_col: str='gene_id',
    tss_upstream: int=2000,
    gene_downstream: int=0,
):
    """Annotate ATAC peaks with HVG overlap.

    Args:
        rna_path: RNA h5ad file
        atac_path: ATAC h5ad file
        gtf_path: Reference GTF file
        output_path: Output ATAC h5ad with annotations
        hvg_col: Boolean column in rna.var marking HVGs
        hvg_file: Optional text file of HVG names
        use_var_names: Use all rna.var_names as HVGs
        peak_col: Column in atac.var containing peaks (default var_names)
        gtf_gene_name_col: Column in GTF for gene symbols
        gtf_gene_id_col: Column in GTF for Ensembl IDs
        tss_upstream: Upstream window in bp (default 2000)
        gene_downstream: Downstream extension in bp (default 0)
    """
    if hvg_file:
        hvg_genes = _read_hvg_list(hvg_file)
    elif use_var_names:
        hvg_genes = list(map(str, rna.var_names))
    elif hvg_col in rna.var.columns:
        mask = rna.var[hvg_col].astype(bool).values
        hvg_genes = list(map(str, rna.var_names[mask]))
    else:
        raise ValueError(f"Could not find HVG list. Specify hvg_file, use_var_names, or ensure rna.var has column '{hvg_col}'.")
    if len(hvg_genes) == 0:
        raise ValueError('HVG list is empty.')
    gene_pr = _load_gene_pr_from_gtf(gtf_path, hvg_genes, gtf_gene_name_col, gtf_gene_id_col)
    gene_pr = _ensure_chr_prefix(gene_pr)
    gene_pr = _extend_gene_bodies(gene_pr, gene_downstream)
    upstream_pr = _make_upstream_windows(gene_pr, tss_upstream)
    if peak_col is None:
        peak_series = pd.Index(map(str, atac.var_names), name='peak')
    else:
        if peak_col not in atac.var.columns:
            raise ValueError(f"Column '{peak_col}' not found in atac.var.")
        peak_series = atac.var[peak_col].astype(str)
        peak_series.index = atac.var_names.astype(str)
    peaks_df = _parse_peak_index(pd.Index(peak_series.values))
    peaks_df['peak_id'] = peak_series.astype(str).values
    peaks_df['ID'] = peaks_df['peak_id']
    peaks_pr = pr.PyRanges(peaks_df)
    peaks_pr = _ensure_chr_prefix(peaks_pr)
    anno = _annotate_peaks_with_genes(peaks_pr, gene_pr, upstream_pr)
    atac.var['hvg_related'] = False
    atac.var['hvg_genes'] = ''
    atac.var['hvg_n'] = 0
    if not anno.empty:
        anno = anno.set_index('peak_id')
        common = atac.var.index.astype(str).intersection(anno.index.astype(str))
        atac.var.loc[common, 'hvg_related'] = True
        atac.var.loc[common, 'hvg_genes'] = anno.loc[common, 'hvg_genes'].astype(str)
        atac.var.loc[common, 'hvg_n'] = anno.loc[common, 'hvg_n'].astype(int)
    print(f"Annotated {atac.var['hvg_related'].sum()} peaks as HVG-related out of {len(atac.var)} total peaks.")
    return atac

def filter_bottom_peaks(adata):
    peak_counts = np.array(adata.X.sum(axis=0)).flatten()
    cutoff = np.percentile(peak_counts, 10)
    keep = peak_counts >= cutoff
    print(f'keep peaks: {keep.sum()} / {len(keep)}')
    adata = adata[:, keep].copy()
    return adata
