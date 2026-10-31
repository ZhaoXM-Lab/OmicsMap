"""Task names and validated scenario defaults; explicit caller settings take priority."""

from copy import deepcopy

TASKS = {
    "atacST": ("atac", "rna", "scATAC → Spatial RNA"),
    "rnaST": ("rna", "rna", "scRNA → Spatial RNA"),
    "adtST": ("protein", "rna", "scProtein → Spatial RNA"),
    "rnaSP": ("rna", "protein", "scRNA → Spatial Protein"),
    "adtSP": ("protein", "protein", "scProtein → Spatial Protein"),
}

PROTEIN_DEFAULTS = {
    "n_groups": 20,
    "N_cells_mean_var_ratio": 0.5,
    "w_sf_mean_var_ratio": 1.0,
    "A_factors_per_location": 5.0,
    "B_groups_per_location": 5.0,
    "m_g_gene_level_prior": {"mean": 1.0, "mean_var_ratio": 2.0, "alpha_mean": 5.0},
    "alpha_g_phi_hyp_prior": {"alpha": 9.0, "beta": 5.0},
    "gene_add_mean_hyp_prior": {"alpha": 1.0, "beta": 50.0},
    "gene_add_alpha_hyp_prior": {"alpha": 6.0, "beta": 3.0},
    "detection_hyp_prior": {"mean_alpha": 10.0},
    "detection_alpha": 150,
}


def mapping_defaults(sc_modality):
    """Return independent settings for ATAC or RNA/protein reference mapping."""
    if sc_modality not in {"atac", "rna", "protein"}:
        raise ValueError("sc_modality must be 'atac', 'rna' or 'protein'.")
    settings = {
        "lambda_prior": 0.5,
        "prior_loss": "kl",
        "learning_rate": 0.4,
        "learning_rate_A": 0.8 if sc_modality == "atac" else 0.1,
        "update_A_each": 10 if sc_modality == "atac" else 100,
        "lambda_moran": 1 if sc_modality == "atac" else 0,
        "lambda_l2": 0 if sc_modality == "atac" else 0.01,
    }
    return settings


def cluster_defaults(sc_modality=None, sp_modality=None):
    """Apply protein priors whenever either input modality is protein."""
    return deepcopy(PROTEIN_DEFAULTS) if "protein" in (sc_modality, sp_modality) else {}
