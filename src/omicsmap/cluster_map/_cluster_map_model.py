'OmicsMap cluster map model utilities.'

from __future__ import annotations
import inspect
import logging
import os
from typing import ClassVar, List, Optional
from uuid import uuid4
import numpy as np
import pandas as pd
import torch
from anndata import AnnData
import pyro
from pyro.infer import Trace_ELBO, TraceEnum_ELBO
from pyro.nn import PyroModule
from . import _data
from ._cluster_map_module import ClusterMapModule, LocationModelLinearDependentWMultiExperimentLocationBackgroundNormLevelGeneAlphaPyroModel
from ._data import ClusterMapAnnDataLoader, ClusterMapDataManager, REGISTRY_KEYS, assign_adata_uuid
from ._pyro_mixin import ExportMixin, QuantileMixin
from ._pyro_train import PyroSampleMixin, PyroSviTrainMixin
logger = logging.getLogger(__name__)
_SETUP_INPUTS_EXCLUDED_PARAMS = {'adata', 'mdata', 'kwargs'}

def _check_if_view(adata: AnnData, copy_if_view: bool=True) -> AnnData:
    if adata.is_view:
        if copy_if_view:
            return adata.copy()
        raise ValueError('AnnData is a view; pass a copy or set copy_if_view=True.')
    return adata

class ClusterMap(QuantileMixin, PyroSampleMixin, PyroSviTrainMixin, ExportMixin):
    """Spatial cell-type abundance model implemented with Pyro."""
    _setup_adata_manager_store: ClassVar[dict] = {}
    _per_instance_manager_store: ClassVar[dict] = {}

    def __init__(
        self,
        adata: AnnData,
        cell_state_df: pd.DataFrame,
        model_class: Optional[PyroModule]=None,
        detection_mean_per_sample: bool=False,
        detection_mean_correction: float=1.0,
        sc_modality=None,
        sp_modality=None,
        **model_kwargs,
    ):
        from ..defaults import cluster_defaults
        for key, value in cluster_defaults(sc_modality, sp_modality).items():
            model_kwargs.setdefault(key, value)
        if sc_modality is not None and sp_modality is not None:
            model_kwargs.setdefault("cross_modal_calibration", sc_modality != sp_modality)
        if "N_cells_per_location" in model_kwargs:
            model_kwargs.setdefault("single_cell_mode", model_kwargs["N_cells_per_location"] == 1)
        pyro.clear_param_store()
        if not np.all(adata.var_names == cell_state_df.index):
            raise ValueError('adata.var_names should match cell_state_df.index, find intersecting variables/genes first')
        self.id = str(uuid4())
        self._adata = adata
        self._adata_manager = self._get_most_recent_anndata_manager(adata, required=True)
        self._register_manager_for_instance(self.adata_manager)
        self.registry_ = self._adata_manager.registry
        self.summary_stats = self._adata_manager.summary_stats
        self.is_trained_ = False
        self._model_summary_string = ''
        self.train_indices_ = None
        self.test_indices_ = None
        self.validation_indices_ = None
        self.history_ = None
        self.mi_ = []
        if model_class is None:
            model_class = LocationModelLinearDependentWMultiExperimentLocationBackgroundNormLevelGeneAlphaPyroModel
        self.cell_state_df_ = cell_state_df
        self.n_factors_ = cell_state_df.shape[1]
        self.factor_names_ = cell_state_df.columns.values
        if not detection_mean_per_sample:
            sc_total = cell_state_df.sum(0).mean()
            sp_total = self.adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY).sum(1).mean()
            self.detection_mean_ = sp_total / model_kwargs.get('N_cells_per_location', 1) / sc_total
            self.detection_mean_ = self.detection_mean_ * detection_mean_correction
            model_kwargs['detection_mean'] = self.detection_mean_
        else:
            sc_total = cell_state_df.sum(0).mean()
            sp_total = self.adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY).sum(1)
            batch = self.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY).flatten()
            sp_total = np.array([sp_total[batch == b].mean() for b in range(self.summary_stats['n_batch'])])
            self.detection_mean_ = sp_total / model_kwargs.get('N_cells_per_location', 1) / sc_total
            self.detection_mean_ = self.detection_mean_ * detection_mean_correction
            model_kwargs['detection_mean'] = self.detection_mean_.reshape((self.summary_stats['n_batch'], 1)).astype('float32')
        detection_alpha = model_kwargs.get('detection_alpha', None)
        if detection_alpha is not None:
            if type(detection_alpha) is dict:
                batch_mapping = self.adata_manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY).categorical_mapping
                self.detection_alpha_ = pd.Series(detection_alpha)[batch_mapping]
                model_kwargs['detection_alpha'] = self.detection_alpha_.values.reshape((self.summary_stats['n_batch'], 1)).astype('float32')
        self.module = ClusterMapModule(model=model_class, n_obs=self.summary_stats['n_cells'], n_vars=self.summary_stats['n_vars'], n_factors=self.n_factors_, n_batch=self.summary_stats['n_batch'], cell_state_mat=self.cell_state_df_.values.astype('float32'), **model_kwargs)
        self._model_summary_string = f"cluster_map model with the following params: \\nn_factors: {self.n_factors_} \\nn_batch: {self.summary_stats['n_batch']} "
        self.init_params_ = self._get_init_params(locals())

    @property
    def adata(self) -> AnnData | None:
        return self._adata

    @property
    def adata_manager(self) -> ClusterMapDataManager:
        return self._adata_manager

    @property
    def registry(self) -> dict:
        return self.registry_

    def to_device(self, device: str | int) -> None:
        self.module.to(torch.device(device))

    @property
    def device(self) -> str:
        return str(self.module.device)

    @classmethod
    def register_manager(cls, adata_manager: ClusterMapDataManager) -> None:
        cls._setup_adata_manager_store[adata_manager.adata_uuid] = adata_manager

    def _register_manager_for_instance(self, adata_manager: ClusterMapDataManager) -> None:
        if self.id not in ClusterMap._per_instance_manager_store:
            ClusterMap._per_instance_manager_store[self.id] = {}
        ClusterMap._per_instance_manager_store[self.id][adata_manager.adata_uuid] = adata_manager

    @classmethod
    def _get_most_recent_anndata_manager(
        cls,
        adata: AnnData,
        required: bool=False,
    ) -> ClusterMapDataManager | None:
        if _data._OMICSMAP_UUID_KEY not in adata.uns:
            if required:
                raise ValueError(f'Please set up your AnnData with {cls.__name__}.setup_anndata first.')
            return None
        adata_id = adata.uns[_data._OMICSMAP_UUID_KEY]
        if adata_id not in cls._setup_adata_manager_store:
            if required:
                raise ValueError(f'Please set up your AnnData with {cls.__name__}.setup_anndata first. It appears the AnnData object has been setup with a different model class.')
            return None
        adata_manager = cls._setup_adata_manager_store[adata_id]
        if adata_manager.adata is not adata:
            raise ValueError('The provided AnnData object does not match the AnnData object previously provided for setup. Use the same AnnData reference that was passed to setup_anndata.')
        return adata_manager

    def get_anndata_manager(
        self,
        adata: AnnData | None,
        required: bool=False,
    ) -> ClusterMapDataManager | None:
        if not adata:
            return None
        if _data._OMICSMAP_UUID_KEY not in adata.uns:
            if required:
                raise ValueError(f'Please set up your AnnData with {self.__class__.__name__}.setup_anndata first.')
            return None
        adata_id = adata.uns[_data._OMICSMAP_UUID_KEY]
        if self.id not in ClusterMap._per_instance_manager_store:
            if required:
                raise AssertionError('Unable to find instance-specific manager store.')
            return None
        if adata_id not in ClusterMap._per_instance_manager_store[self.id]:
            if required:
                raise AssertionError('Please call `self._validate_anndata` on this AnnData object first.')
            return None
        adata_manager = ClusterMap._per_instance_manager_store[self.id][adata_id]
        if adata_manager.adata is not adata:
            logger.info('AnnData object appears to be a copy. Attempting to transfer setup.')
            assign_adata_uuid(adata, overwrite=True)
            adata_manager = self.adata_manager.transfer_fields(adata)
            self._register_manager_for_instance(adata_manager)
        return adata_manager

    def _validate_anndata(self, adata: AnnData | None=None, copy_if_view: bool=True) -> AnnData:
        if adata is None:
            adata = self.adata
        assert adata is not None
        adata = _check_if_view(adata, copy_if_view=copy_if_view)
        adata_manager = self.get_anndata_manager(adata)
        if adata_manager is None:
            logger.info('Input AnnData not registered on this model instance; transferring setup.')
            self._register_manager_for_instance(self.adata_manager.transfer_fields(adata))
        else:
            adata_manager.validate()
        return adata

    def _make_data_loader(
        self,
        adata: AnnData,
        indices=None,
        batch_size: int | None=None,
        shuffle: bool=False,
        data_loader_class=None,
        **data_loader_kwargs,
    ):
        adata_manager = self.get_anndata_manager(adata)
        if adata_manager is None:
            raise AssertionError('AnnDataManager not found. Call `self._validate_anndata` before creating a data loader.')
        adata = adata_manager.adata
        if batch_size is None:
            batch_size = _data.batch_size
        if indices is None:
            indices = np.arange(adata.n_obs)
        if data_loader_class is None:
            data_loader_class = ClusterMapAnnDataLoader
        if 'num_workers' not in data_loader_kwargs:
            data_loader_kwargs['num_workers'] = _data.dl_num_workers
        if 'persistent_workers' not in data_loader_kwargs:
            data_loader_kwargs['persistent_workers'] = _data.dl_persistent_workers
        return data_loader_class(adata_manager, shuffle=shuffle, indices=indices, batch_size=batch_size, **data_loader_kwargs)

    @staticmethod
    def _get_setup_method_args(**setup_locals) -> dict:
        cls = setup_locals.pop('cls')
        model_name = cls.__name__
        setup_args = {}
        for (k, v) in setup_locals.items():
            if k not in _SETUP_INPUTS_EXCLUDED_PARAMS:
                setup_args[k] = v
        return {_data._MODEL_NAME_KEY: model_name, _data._SETUP_METHOD_NAME: 'setup_anndata', _data._SETUP_ARGS_KEY: setup_args}

    def _get_user_attributes(self):
        attributes = inspect.getmembers(self, lambda a: not inspect.isroutine(a))
        attributes = [a for a in attributes if not (a[0].startswith('__') and a[0].endswith('__'))]
        attributes = [a for a in attributes if not a[0].startswith('_abc_')]
        return attributes

    def get_var_names(self, legacy_mudata_format: bool=False) -> list:
        if self.adata is None:
            raise ValueError('AnnData is not attached; cannot get variable names.')
        return self.adata.var_names.tolist()

    def save(
        self,
        dir_path: str,
        prefix: str | None=None,
        overwrite: bool=False,
        save_anndata: bool=False,
        save_kwargs: dict | None=None,
        **anndata_write_kwargs,
    ):
        """Save module weights, initialization parameters and the Pyro parameter store."""
        if os.path.exists(dir_path) and (not overwrite):
            raise ValueError(f'{dir_path} already exists. Pass overwrite=True to replace, or choose another path.')
        os.makedirs(dir_path, exist_ok=True)
        file_name_prefix = prefix or ''
        save_kwargs = save_kwargs or {}
        MODEL_FNAME = 'model.pt'
        MODEL_STATE_DICT_KEY = 'model_state_dict'
        VAR_NAMES_KEY = 'var_names'
        ATTR_DICT_KEY = 'attr_dict'
        ADATA_FNAME = 'adata.h5ad'
        if save_anndata and self.adata is not None:
            self.adata.write(os.path.join(dir_path, f'{file_name_prefix}{ADATA_FNAME}'), **anndata_write_kwargs)
        model_save_path = os.path.join(dir_path, f'{file_name_prefix}{MODEL_FNAME}')
        model_state_dict = self.module.state_dict()
        model_state_dict['pyro_param_store'] = pyro.get_param_store().get_state()
        var_names = self.get_var_names()
        user_attributes = self._get_user_attributes()
        user_attributes = {a[0]: a[1] for a in user_attributes if len(a[0]) and a[0][-1] == '_'}
        torch.save({MODEL_STATE_DICT_KEY: model_state_dict, VAR_NAMES_KEY: var_names, ATTR_DICT_KEY: user_attributes}, model_save_path, **save_kwargs)

    def _get_init_params(self, locals_dict: dict):
        init = self.__init__
        sig = inspect.signature(init)
        parameters = list(sig.parameters.values())
        init_param_names = [p.name for p in parameters]
        all_params = {p: locals_dict[p] for p in locals_dict if p in init_param_names}
        all_params = {k: v for (k, v) in all_params.items() if not isinstance(v, AnnData) and k not in ('adata', 'registry')}
        non_var_names = [p.name for p in parameters if p.kind != p.VAR_KEYWORD]
        var_names = [p.name for p in parameters if p.kind == p.VAR_KEYWORD]
        non_var_params = {k: v for (k, v) in all_params.items() if k in non_var_names}
        var_params = {k: v for (k, v) in all_params.items() if k in var_names}
        return {'kwargs': var_params, 'non_kwargs': non_var_params}

    @classmethod
    def setup_anndata(
        cls,
        adata: AnnData,
        layer: Optional[str]=None,
        batch_key: Optional[str]=None,
        labels_key: Optional[str]=None,
        categorical_covariate_keys: Optional[List[str]]=None,
        continuous_covariate_keys: Optional[List[str]]=None,
        **kwargs,
    ):
        """Register X, batch, and indices required by ClusterMap without Rich visualization."""
        if not isinstance(adata, AnnData):
            raise TypeError(f'setup_anndata requires AnnData; received {type(adata).__name__}. Do not pass adata.raw or adata.raw.copy(), which returns Raw without .obs.')
        setup_method_args = cls._get_setup_method_args(**locals())
        adata.obs['_indices'] = np.arange(adata.n_obs).astype('int64')
        dm = ClusterMapDataManager(setup_method_args=setup_method_args)
        dm.register_fields(adata, layer=layer, batch_key=batch_key, labels_key=labels_key, categorical_covariate_keys=categorical_covariate_keys, continuous_covariate_keys=continuous_covariate_keys, model_name=cls.__name__, **kwargs)
        cls.register_manager(dm)

    def train(
        self,
        max_epochs: int=30000,
        batch_size: int=None,
        train_size: float=1,
        lr: float=0.002,
        num_particles: int=1,
        scale_elbo: float=1.0,
        **kwargs,
    ):
        kwargs['max_epochs'] = max_epochs
        kwargs['batch_size'] = batch_size
        kwargs['train_size'] = train_size
        kwargs['lr'] = lr
        if 'plan_kwargs' not in kwargs.keys():
            kwargs['plan_kwargs'] = dict()
        if getattr(self.module.model, 'discrete_variables', None) and len(self.module.model.discrete_variables) > 0:
            kwargs['plan_kwargs']['loss_fn'] = TraceEnum_ELBO(num_particles=num_particles)
        else:
            kwargs['plan_kwargs']['loss_fn'] = Trace_ELBO(num_particles=num_particles)
        if scale_elbo != 1.0:
            if scale_elbo is None:
                scale_elbo = 1.0 / (self.summary_stats['n_cells'] * self.summary_stats['n_vars'])
            kwargs['plan_kwargs']['scale_elbo'] = scale_elbo
        super().train(**kwargs)

    def export_posterior(
        self,
        adata,
        sample_kwargs: Optional[dict]=None,
        export_slot: str='mod',
        add_to_obsm: list=['means', 'stds', 'q05', 'q95'],
        use_quantiles: bool=False,
    ):
        sample_kwargs = sample_kwargs if isinstance(sample_kwargs, dict) else dict()
        if use_quantiles:
            add_to_obsm = [i for i in add_to_obsm if i not in ['means', 'stds'] and 'q' in i]
            if len(add_to_obsm) == 0:
                raise ValueError("No quantiles to export - please add add_to_obsm=['q05', 'q50', 'q95'].")
            self.samples = dict()
            for i in add_to_obsm:
                q = float(f'0.{i[1:]}')
                self.samples[f'post_sample_{i}'] = self.posterior_quantile(q=q, **sample_kwargs)
        else:
            self.samples = self.sample_posterior(**sample_kwargs)
        adata.uns[export_slot] = self._export2adata(self.samples)
        for k in add_to_obsm:
            sample_df = self.sample2df_obs(self.samples, site_name='w_sf', summary_name=k, name_prefix='cell_abundance')
            try:
                adata.obsm[f'{k}_cell_abundance_w_sf'] = sample_df.loc[adata.obs.index, :]
            except ValueError:
                adata.obs[sample_df.columns] = sample_df.loc[adata.obs.index, :]
        return adata
