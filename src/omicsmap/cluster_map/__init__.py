'OmicsMap init utilities.'

from pyro.distributions import constraints
from pyro.distributions.transforms import SoftplusTransform
from torch.distributions import biject_to, transform_to
from ._cluster_map_model import ClusterMap
from ._cluster_map_module import LocationModelLinearDependentWMultiExperimentLocationBackgroundNormLevelGeneAlphaPyroModel
from .reference_utils import compute_cluster_averages, filter_genes

@biject_to.register(constraints.positive)
@transform_to.register(constraints.positive)
def _transform_to_positive(constraint):
    return SoftplusTransform()
__all__ = ['ClusterMap', 'LocationModelLinearDependentWMultiExperimentLocationBackgroundNormLevelGeneAlphaPyroModel', 'compute_cluster_averages', 'filter_genes']
