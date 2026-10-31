"""OmicsMap: map single-cell modalities to spatial molecular measurements."""

from ._version import __version__
from .defaults import TASKS, cluster_defaults, mapping_defaults
from .model_utils import adata_to_cluster_expression, map_cells_to_space, pick_gpu_by_nvidia_smi, pp_adatas
from .preprocess import data_preprocess
from .projection import binarize_cell_types, generate_spatial_modality
from .utils import one_hot_encoding, project_cell_annotations

__all__ = [
    "__version__", "TASKS", "cluster_defaults", "mapping_defaults",
    "adata_to_cluster_expression", "map_cells_to_space", "pick_gpu_by_nvidia_smi",
    "pp_adatas", "data_preprocess", "binarize_cell_types",
    "generate_spatial_modality", "one_hot_encoding", "project_cell_annotations",
]


_LAZY_EXPORTS = {'adata_to_cluster_expression': 'model_utils',
 'build_association_prior_from_peak_gene_mapping': 'preprocess',
 'build_gene_kernel_from_ppi_and_st': 'preprocess',
 'clr_normalize': 'preprocess',
 'data_preprocess': 'preprocess',
 'map_cells_to_space': 'model_utils',
 'one_hot_encoding': 'utils',
 'pick_gpu_by_nvidia_smi': 'model_utils',
 'pp_adatas': 'model_utils',
 'project_cell_annotations': 'utils',
 'smooth_sc_by_latent': 'preprocess',
 'tfidf_adata': 'preprocess'}


def __getattr__(name):
    """Keep retained utility functions available from the package root."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module("." + _LAZY_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = sorted(set(__all__) | set(_LAZY_EXPORTS))
