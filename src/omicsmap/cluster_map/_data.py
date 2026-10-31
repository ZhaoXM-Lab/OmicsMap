"""Minimal AnnData registry, tensor dictionaries, and data loaders for training and sampling."""
from __future__ import annotations
import copy
from types import SimpleNamespace
from typing import Any, NamedTuple, Optional
from uuid import uuid4
import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from scipy.sparse import issparse
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler
PACKAGE_VERSION = '0.2.0'
_OMICSMAP_UUID_KEY = '_omicsmap_uuid'
_MANAGER_UUID_KEY = '_omicsmap_manager_uuid'
_OMICSMAP_VERSION_KEY = '_omicsmap_version'
_MODEL_NAME_KEY = 'model_name'
_SETUP_ARGS_KEY = 'setup_args'
_SETUP_METHOD_NAME = 'setup_method'

class REGISTRY_KEYS_NT(NamedTuple):
    X_KEY: str = 'X'
    BATCH_KEY: str = 'batch'
    INDICES_KEY: str = 'ind_x'
REGISTRY_KEYS = REGISTRY_KEYS_NT()
batch_size = 128
seed = 0
dl_num_workers = 0
dl_persistent_workers = False
warnings_stacklevel = 2

def _ensure_omicsmap_uuid(adata: AnnData) -> None:
    if _OMICSMAP_UUID_KEY not in adata.uns:
        adata.uns[_OMICSMAP_UUID_KEY] = str(uuid4())

def assign_adata_uuid(adata: AnnData, *, overwrite: bool=False) -> None:
    if _OMICSMAP_UUID_KEY not in adata.uns or overwrite:
        adata.uns[_OMICSMAP_UUID_KEY] = str(uuid4())

class ClusterMapDataManager:
    """Extract X, batch, and ind_x from AnnData for dataset batch sampling."""

    def __init__(self, setup_method_args: Optional[dict]=None) -> None:
        self.id = str(uuid4())
        self.adata: Optional[AnnData] = None
        self.setup_method_args = setup_method_args or {}
        self._tensor_data: dict[str, Any] = {}
        self._batch_state: Optional[SimpleNamespace] = None
        self.summary_stats: dict[str, int] = {}
        self._registry: dict[str, Any] = {}

    @property
    def adata_uuid(self) -> str:
        if self.adata is None:
            raise AssertionError('AnnData not registered')
        return self.adata.uns[_OMICSMAP_UUID_KEY]

    @property
    def registry(self) -> dict:
        return self._registry

    def register_fields(
        self,
        adata: AnnData,
        layer: Optional[str],
        batch_key: Optional[str],
        labels_key: Optional[str],
        categorical_covariate_keys: Optional[list],
        continuous_covariate_keys: Optional[list],
        model_name: str,
        **_,
    ) -> None:
        if self.adata is not None:
            raise AssertionError('Already registered')
        _ensure_omicsmap_uuid(adata)
        adata.uns[_MANAGER_UUID_KEY] = self.id
        self.adata = adata
        if layer is None:
            x = adata.X
        else:
            x = adata.layers[layer]
        self._tensor_data[REGISTRY_KEYS.X_KEY] = x
        if batch_key is None:
            batch = np.zeros((adata.n_obs, 1), dtype=np.int64)
            categories = np.array(['batch0'], dtype=object)
        else:
            s = adata.obs[batch_key]
            cat = pd.Categorical(s)
            batch = np.asarray(cat.codes, dtype=np.int64).reshape(-1, 1)
            categories = np.asarray(cat.categories.values, dtype=object)
        n_batch = int(len(categories))
        self._batch_state = SimpleNamespace(categorical_mapping=pd.Index(categories), original_key=batch_key)
        self._tensor_data[REGISTRY_KEYS.BATCH_KEY] = batch
        ind = np.arange(adata.n_obs, dtype=np.int64).reshape(-1, 1)
        self._tensor_data[REGISTRY_KEYS.INDICES_KEY] = ind
        self.summary_stats = {'n_cells': int(adata.n_obs), 'n_vars': int(adata.n_vars), 'n_batch': n_batch}
        setup_args = {'layer': layer, 'batch_key': batch_key, 'labels_key': labels_key, 'categorical_covariate_keys': categorical_covariate_keys, 'continuous_covariate_keys': continuous_covariate_keys}
        self._registry = {_OMICSMAP_VERSION_KEY: PACKAGE_VERSION, _MODEL_NAME_KEY: model_name, _SETUP_ARGS_KEY: setup_args, _SETUP_METHOD_NAME: 'setup_anndata'}

    def get_from_registry(self, registry_key: str):
        if self.adata is None:
            raise AssertionError('Call register_fields first')
        return self._tensor_data[registry_key]

    def get_state_registry(self, registry_key: str) -> SimpleNamespace:
        if self.adata is None:
            raise AssertionError('Call register_fields first')
        if registry_key == REGISTRY_KEYS.BATCH_KEY:
            return self._batch_state
        raise KeyError(registry_key)

    def validate(self) -> None:
        pass

    def transfer_fields(
        self,
        adata_target: AnnData,
        source_registry: Optional[dict]=None,
        **__,
    ) -> ClusterMapDataManager:
        new_mgr = ClusterMapDataManager(setup_method_args=self.setup_method_args)
        args = self._registry.get(_SETUP_ARGS_KEY, {})
        new_mgr.register_fields(adata_target, layer=args.get('layer'), batch_key=args.get('batch_key'), labels_key=args.get('labels_key'), categorical_covariate_keys=args.get('categorical_covariate_keys'), continuous_covariate_keys=args.get('continuous_covariate_keys'), model_name=self._registry.get(_MODEL_NAME_KEY, 'ClusterMap'))
        return new_mgr

    def create_torch_dataset(
        self,
        indices=None,
        data_and_attributes=None,
        load_sparse_tensor: bool=False,
    ):
        return ClusterMapTorchDataset(self, indices=indices, load_sparse_tensor=load_sparse_tensor)

class ClusterMapTorchDataset(Dataset):

    def __init__(
        self,
        adata_manager: ClusterMapDataManager,
        indices=None,
        load_sparse_tensor: bool=False,
    ):
        if adata_manager.adata is None:
            raise ValueError('register_fields first')
        self.adata_manager = adata_manager
        self.load_sparse_tensor = load_sparse_tensor
        n = adata_manager.adata.n_obs
        if indices is None:
            self.indices = np.arange(n, dtype=np.int64)
        else:
            self.indices = np.asarray(indices, dtype=np.int64)
        self._data = {REGISTRY_KEYS.X_KEY: adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY), REGISTRY_KEYS.BATCH_KEY: adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY), REGISTRY_KEYS.INDICES_KEY: adata_manager.get_from_registry(REGISTRY_KEYS.INDICES_KEY)}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            index = [int(index)]
        index = np.asarray(index, dtype=np.int64)
        rows = self.indices[index]
        out: dict = {}
        for (key, data) in self._data.items():
            if key == REGISTRY_KEYS.X_KEY:
                x = data[rows]
                if issparse(x):
                    if self.load_sparse_tensor:
                        raise NotImplementedError('sparse torch tensor path not implemented')
                    x = x.toarray()
                out[key] = x.astype(np.float32, copy=False)
            else:
                sl = data[rows]
                out[key] = sl.astype(np.int64, copy=False)
        return {k: torch.as_tensor(v) for (k, v) in out.items()}

class ClusterMapAnnDataLoader(DataLoader):

    def __init__(
        self,
        adata_manager,
        indices=None,
        batch_size: int=128,
        shuffle: bool=False,
        drop_last: bool=False,
        load_sparse_tensor: bool=False,
        **kwargs,
    ):
        if indices is None:
            indices = np.arange(adata_manager.adata.shape[0])
        else:
            if hasattr(indices, 'dtype') and indices.dtype == np.dtype(bool):
                indices = np.where(indices)[0].ravel()
            indices = np.asarray(indices)
        self.indices = indices
        self.dataset = adata_manager.create_torch_dataset(indices=indices, load_sparse_tensor=load_sparse_tensor)
        dataset = self.dataset
        if 'num_workers' not in kwargs:
            kwargs['num_workers'] = dl_num_workers
        if 'persistent_workers' not in kwargs:
            kwargs['persistent_workers'] = dl_persistent_workers
        sampler_cls = SequentialSampler if not shuffle else RandomSampler
        sampler = BatchSampler(sampler=sampler_cls(dataset), batch_size=batch_size, drop_last=drop_last)
        kwargs = copy.deepcopy(kwargs)
        kwargs.update({'batch_size': None, 'shuffle': False, 'sampler': sampler})
        super().__init__(dataset, **kwargs)

    def on_after_batch_transfer(self, batch, dataloader_idx=0):
        if self.dataset.load_sparse_tensor:
            for (key, val) in batch.items():
                layout = val.layout if isinstance(val, torch.Tensor) else None
                if layout in (torch.sparse_csr, torch.sparse_csc):
                    batch[key] = val.to_dense()
        return batch
