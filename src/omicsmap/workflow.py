"""Reproduce the scenario workflow: cluster prior, modality preprocessing, mapping.

Reference signatures use rounded counts and shared features, as in the original
scenario scripts. Mapping preprocessing is performed independently on the original
inputs. Optional PPI expansion affects preprocessing; the kernel is passed to the
optimizer only when explicitly requested, matching the reference scenario script.
"""

from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .defaults import TASKS
from .model_utils import map_cells_to_space
from .preprocess import data_preprocess
from .projection import binarize_cell_types, generate_spatial_modality
from .utils import project_cell_annotations


def set_random_seed(seed):
    """Initialize the same random generators as the reference scenario scripts."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def estimate_cell_type_prior(
    adata_sc, adata_sp, sc_modality, sp_modality, expected_cells,
    annotation="cell_type", max_epochs=30000, accelerator="gpu",
    num_samples=1000, output_dir=None, model_kwargs=None,
):
    """Fit cluster abundance using shared, filtered rounded-count signatures.

    ATAC inputs for this step must already be gene activity values, or include
    gene-aligned features shared with the spatial assay. Peak-only matrices need
    a separate gene-activity reference; the mapping step still uses ATAC peaks.
    """
    from .cluster_map import ClusterMap, compute_cluster_averages, filter_genes

    reference, spatial = adata_sc.copy(), adata_sp.copy()
    for adata in (reference, spatial):
        adata.var_names_make_unique()
        if sparse.issparse(adata.X):
            adata.X.data = np.round(adata.X.data).astype(int)
        else:
            adata.X = np.round(adata.X).astype(int)
    spatial.var["MT_gene"] = spatial.var_names.str.startswith(("MT-", "mt-"))
    mt = spatial[:, spatial.var["MT_gene"].values].X
    spatial.obsm["MT"] = mt.toarray() if sparse.issparse(mt) else np.asarray(mt)
    spatial = spatial[:, ~spatial.var["MT_gene"].values].copy()
    selected = filter_genes(
        reference, cell_count_cutoff=5,
        cell_percentage_cutoff2=0.03, nonz_mean_cutoff=1.12,
    )
    genes = spatial.var_names.intersection(selected)
    if len(genes) == 0:
        raise ValueError("Cluster prior needs shared gene-aligned features; supply a gene-activity reference for peak-only ATAC.")
    reference = reference[:, genes].copy()
    reference.raw = reference.copy()
    signatures = compute_cluster_averages(reference, labels=annotation, use_raw=True)
    intersect = np.intersect1d(spatial.var_names, signatures.index)
    spatial = spatial[:, intersect].copy()
    signatures = signatures.loc[intersect].copy()
    ClusterMap.setup_anndata(adata=spatial)
    kwargs = dict(model_kwargs or {})
    kwargs.setdefault("N_cells_per_location", expected_cells)
    model = ClusterMap(
        spatial, cell_state_df=signatures, sc_modality=sc_modality,
        sp_modality=sp_modality, **kwargs,
    )
    train_kwargs = {} if output_dir is None else {"default_root_dir": str(output_dir)}
    model.train(max_epochs=max_epochs, batch_size=None, train_size=1, accelerator=accelerator, **train_kwargs)
    spatial = model.export_posterior(
        spatial, sample_kwargs={"num_samples": num_samples, "batch_size": model.adata.n_obs, "accelerator": accelerator},
    )
    prior = spatial.obsm["means_cell_abundance_w_sf"].copy()
    prior.columns = prior.columns.str.replace("^meanscell_abundance_w_sf_", "", regex=True)
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        model.save(str(output / "cluster_model"), overwrite=True)
        spatial.write_h5ad(output / "cluster_posterior.h5ad")
        prior.to_csv(output / "cell_type_prior.csv")
    return prior


def run_mapping(
    adata_sc, adata_sp, task, prior_df, expected_cells,
    annotation="cell_type", device="cpu", seed=2, num_epochs=2000,
    ppi_path=None, gtf_path=None, reference_gene_col="Gene",
    use_gene_kernel=False, mapping_kwargs=None,
):
    """Return mapping, processed spatial data and the generated spatial modality.

    Single-cell inputs are shuffled after spatial inputs using the same seeded
    RandomState as the scenario scripts. Protein-target tasks use one expected
    cell per location. The original full feature matrix is retained for projection.
    """
    sc_modality, sp_modality, description = TASKS[task]
    if sp_modality == "protein":
        expected_cells = 1
    set_random_seed(seed)
    single_cell, spatial = adata_sc.copy(), adata_sp.copy()
    single_cell.var_names_make_unique()
    spatial.var_names_make_unique()
    rng = np.random.RandomState(seed)
    spatial = spatial[rng.permutation(spatial.n_obs)].copy()
    single_cell = single_cell[rng.permutation(single_cell.n_obs)].copy()
    if sc_modality != "atac":
        single_cell.var[reference_gene_col] = single_cell.var_names
    full_single_cell = single_cell.copy()
    import squidpy as sq
    sq.gr.spatial_neighbors(spatial, set_diag=False)
    spatial, single_cell, association_prior, gene_kernel = data_preprocess(
        spatial, single_cell, sc_modality=sc_modality, sp_modality=sp_modality,
        PPI_path=ppi_path, gtf_path=gtf_path, reference_gene_col=reference_gene_col,
    )
    if expected_cells == 1:
        prior_df = binarize_cell_types(prior_df)
    kwargs = dict(mapping_kwargs or {})
    kwargs.setdefault("n_batch", 2 if spatial.n_obs > 10000 else 1)
    if use_gene_kernel:
        kwargs["gene_kernel"] = gene_kernel
    mapping = map_cells_to_space(
        single_cell, spatial, association_prior=association_prior,
        cluster_label=annotation, device=device, prior_df=prior_df,
        sc_modality=sc_modality, expected_cells=expected_cells,
        num_epochs=num_epochs, **kwargs,
    )
    project_cell_annotations(mapping, spatial, annotation=annotation, expected_cells=expected_cells)
    generated = generate_spatial_modality(full_single_cell, mapping, spatial)
    mapping.uns["task"] = task
    mapping.uns["task_description"] = description
    return mapping, spatial, generated
