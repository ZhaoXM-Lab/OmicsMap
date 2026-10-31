"""Pyro training plans, Lightning runners, data splitters, and sampling mixins."""
from __future__ import annotations
import gc
import logging
from abc import abstractmethod
import sys
import warnings
from collections.abc import Callable, Iterable
from functools import wraps
from inspect import signature
from math import ceil, floor
from typing import TYPE_CHECKING, Any, Literal
import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pyro
import pyro.poutine as poutine
import torch
from lightning.pytorch import Trainer as LightningTrainer
from lightning.pytorch.callbacks import Callback, EarlyStopping, LearningRateMonitor, ProgressBar
from lightning.pytorch.trainer.connectors.accelerator_connector import _AcceleratorConnector
from pyro.infer import Predictive
from pyro.nn import PyroModule
from torch import nn as nn
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler
from tqdm.auto import tqdm
from . import _data
from ._data import REGISTRY_KEYS
if TYPE_CHECKING:
    from anndata import AnnData
logger = logging.getLogger(__name__)

def parse_device_args(
    accelerator: str='auto',
    devices: int | list[int] | str='auto',
    return_device: Literal['torch', 'jax'] | None=None,
    validate_single_device: bool=False,
):
    valid = [None, 'torch', 'jax']
    if return_device not in valid:
        raise ValueError(f'`return_device` must be one of {valid}')
    _validate_single_device = validate_single_device and devices != 'auto'
    cond1 = isinstance(devices, list) and len(devices) > 1
    cond2 = isinstance(devices, str) and ',' in devices
    cond3 = devices == -1
    if _validate_single_device and (cond1 or cond2 or cond3):
        raise ValueError('Only a single device can be specified for `device`.')
    connector = _AcceleratorConnector(accelerator=accelerator, devices=devices)
    _accelerator = connector._accelerator_flag
    _devices = connector._devices_flag
    if _accelerator in ['tpu', 'ipu', 'hpu']:
        warnings.warn(f'The selected accelerator `{_accelerator}` has not been extensively tested with ClusterMap.', UserWarning, stacklevel=_data.warnings_stacklevel)
    elif _accelerator == 'mps' and accelerator == 'auto':
        connector = _AcceleratorConnector(accelerator='cpu', devices=devices)
        _accelerator = connector._accelerator_flag
        _devices = connector._devices_flag
        warnings.warn("`accelerator` has been automatically set to `cpu` although 'mps' exists.", UserWarning, stacklevel=_data.warnings_stacklevel)
    if isinstance(_devices, list):
        device_idx = _devices[0]
    elif isinstance(_devices, str) and ',' in _devices:
        device_idx = _devices.split(',')[0]
    else:
        device_idx = _devices
    if devices == 'auto' and _accelerator != 'cpu':
        _devices = [device_idx]
    if return_device is None:
        return (_accelerator, _devices)
    if return_device == 'torch':
        device = torch.device('cpu')
        if _accelerator != 'cpu':
            device = torch.device(f'{_accelerator}:{device_idx}')
        return (_accelerator, _devices, device)
    if return_device == 'jax':
        raise NotImplementedError('ClusterMap uses PyTorch only.')
    return (_accelerator, _devices)

def _apply_to_collection(
    data: Any,
    dtype: type | tuple,
    function: Callable,
    *args,
    **kwargs,
) -> Any:
    if isinstance(data, dtype):
        return function(data, *args, **kwargs)
    if isinstance(data, tuple):
        return tuple((_apply_to_collection(d, dtype, function, *args, **kwargs) for d in data))
    if isinstance(data, dict):
        return {k: _apply_to_collection(v, dtype, function, *args, **kwargs) for (k, v) in data.items()}
    if isinstance(data, list):
        return [_apply_to_collection(d, dtype, function, *args, **kwargs) for d in data]
    return data

def _move_data_to_device(batch: Any, device: torch.device) -> Any:

    def batch_to(data: torch.Tensor) -> torch.Tensor:
        kwargs = {'non_blocking': True} if isinstance(data, torch.Tensor) else {}
        return data.to(device, **kwargs)
    return _apply_to_collection(batch, dtype=torch.Tensor, function=batch_to)

def auto_move_data(fn: Callable) -> Callable:

    @wraps(fn)
    def auto_transfer_args(self, *args, **kwargs):
        if not isinstance(self, nn.Module):
            return fn(self, *args, **kwargs)
        if self.training:
            return fn(self, *args, **kwargs)
        device = list({p.device for p in self.parameters()})
        if len(device) > 1:
            raise RuntimeError('Module tensors on multiple devices.')
        device = device[0]
        args = _move_data_to_device(args, device)
        kwargs = _move_data_to_device(kwargs, device)
        return fn(self, *args, **kwargs)
    return auto_transfer_args

class AutoMoveDataPredictive(Predictive):

    @auto_move_data
    def forward(self, *args, **kwargs):
        return super().forward(*args, **kwargs)

class PyroBaseModuleClass(nn.Module):

    def __init__(self, on_load_kwargs: dict | None=None):
        super().__init__()
        self.on_load_kwargs = on_load_kwargs or {}

    @staticmethod
    @abstractmethod
    def _get_fn_args_from_batch(tensor_dict: dict[str, torch.Tensor]) -> Iterable | dict:
        pass

    @property
    @abstractmethod
    def model(self):
        pass

    @property
    @abstractmethod
    def guide(self):
        pass

    @property
    def list_obs_plate_vars(self):
        return {'name': '', 'in': [], 'sites': {}}

    def on_load(self, model, **kwargs):
        pyro.clear_param_store()
        old_history = model.history_.copy() if model.history_ is not None else None
        model.train(max_steps=1, **self.on_load_kwargs)
        model.history_ = old_history
        if 'pyro_param_store' in kwargs:
            pyro.get_param_store().set_state(kwargs['pyro_param_store'])

    def create_predictive(
        self,
        model: Callable | None=None,
        posterior_samples: dict | None=None,
        guide: Callable | None=None,
        num_samples: int | None=None,
        return_sites: tuple[str, ...]=(),
        parallel: bool=False,
    ) -> Predictive:
        if model is None:
            model = self.model
        if guide is None:
            guide = self.guide
        predictive = AutoMoveDataPredictive(model=model, posterior_samples=posterior_samples, guide=guide, num_samples=num_samples, return_sites=return_sites, parallel=parallel)
        predictive.eval()
        return predictive

    def forward(self, *args: Any, **kwargs: Any):
        return self.model(*args, **kwargs)

    @property
    def device(self) -> torch.device:
        p = next(self.parameters(), None)
        if p is not None:
            return p.device
        b = next(self.buffers(), None)
        if b is not None:
            return b.device
        return torch.device('cpu')

def _compute_kl_weight(
    epoch: int,
    step: int,
    n_epochs_kl_warmup: int | None,
    n_steps_kl_warmup: int | None,
    max_kl_weight: float=1.0,
    min_kl_weight: float=0.0,
) -> float | torch.Tensor:
    if min_kl_weight > max_kl_weight:
        raise ValueError(f'min_kl_weight={min_kl_weight} is larger than max_kl_weight={max_kl_weight}.')
    slope = max_kl_weight - min_kl_weight
    if n_epochs_kl_warmup:
        if epoch < n_epochs_kl_warmup:
            return slope * (epoch / n_epochs_kl_warmup) + min_kl_weight
    elif n_steps_kl_warmup:
        if step < n_steps_kl_warmup:
            return slope * (step / n_steps_kl_warmup) + min_kl_weight
    return max_kl_weight

class LowLevelPyroTrainingPlan(pl.LightningModule):

    def __init__(
        self,
        pyro_module: PyroBaseModuleClass,
        loss_fn: pyro.infer.ELBO | None=None,
        optim: type[torch.optim.Optimizer] | None=None,
        optim_kwargs: dict | None=None,
        n_steps_kl_warmup: int | None=None,
        n_epochs_kl_warmup: int | None=400,
        scale_elbo: float=1.0,
    ):
        super().__init__()
        self.module = pyro_module
        self._n_obs_training = None
        optim_kwargs = optim_kwargs if isinstance(optim_kwargs, dict) else {}
        if 'lr' not in optim_kwargs.keys():
            optim_kwargs.update({'lr': 0.001})
        self.optim_kwargs = optim_kwargs
        self.loss_fn = pyro.infer.Trace_ELBO() if loss_fn is None else loss_fn
        self.optim = torch.optim.Adam if optim is None else optim
        self.n_steps_kl_warmup = n_steps_kl_warmup
        self.n_epochs_kl_warmup = n_epochs_kl_warmup
        self.use_kl_weight = False
        if isinstance(self.module.model, PyroModule):
            self.use_kl_weight = 'kl_weight' in signature(self.module.model.forward).parameters
        elif callable(self.module.model):
            self.use_kl_weight = 'kl_weight' in signature(self.module.model).parameters
        self.scale_elbo = scale_elbo
        self.scale_fn = lambda obj: poutine.scale(obj, self.scale_elbo) if self.scale_elbo != 1 else obj
        self.differentiable_loss_fn = self.loss_fn.differentiable_loss
        self.training_step_outputs = []

    def setup(self, stage: str | None=None) -> None:
        """Run before configure_optimizers: Pyro AutoGuide registers trainable parameters after its first forward pass."""
        if stage == 'fit':
            self._warmup_pyro_guide_for_optimizer()

    def _warmup_pyro_guide_for_optimizer(self) -> None:
        m = self.module
        n_vars = int(m.model.n_vars)
        n_obs = int(getattr(m.model, 'n_obs', 2) or 2)
        bs = min(2, max(1, n_obs))
        tensor_dict = {REGISTRY_KEYS.X_KEY: torch.zeros(bs, n_vars, dtype=torch.float32), REGISTRY_KEYS.INDICES_KEY: torch.arange(bs, dtype=torch.long).reshape(-1, 1), REGISTRY_KEYS.BATCH_KEY: torch.zeros(bs, 1, dtype=torch.long)}
        (args, kwargs) = m._get_fn_args_from_batch(tensor_dict)
        with torch.enable_grad():
            m.guide(*args, **kwargs)

    def training_step(self, batch, batch_idx):
        (args, kwargs) = self.module._get_fn_args_from_batch(batch)
        if self.use_kl_weight:
            kwargs.update({'kl_weight': self.kl_weight})
        loss = self.differentiable_loss_fn(self.scale_fn(self.module.model), self.scale_fn(self.module.guide), *args, **kwargs)
        out_dict = {'loss': loss}
        self.training_step_outputs.append(out_dict)
        return out_dict

    def on_train_epoch_end(self):
        outputs = self.training_step_outputs
        elbo = 0
        n = 0
        for out in outputs:
            elbo += out['loss']
            n += 1
        if n > 0:
            elbo /= n
        self.log('elbo_train', elbo, prog_bar=True)
        self.training_step_outputs.clear()

    def configure_optimizers(self):
        params = [p for p in self.module.parameters() if p.requires_grad]
        if not params:
            params = [p for p in pyro.get_param_store().values() if isinstance(p, torch.Tensor) and getattr(p, 'requires_grad', False)]
        if not params:
            raise RuntimeError("The optimizer has no trainable parameters: the Pyro guide has not been materialized. Ensure TrainingPlan.setup('fit') has run.")
        return self.optim(params, **self.optim_kwargs)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @property
    def kl_weight(self):
        return _compute_kl_weight(self.current_epoch, self.global_step, self.n_epochs_kl_warmup, self.n_steps_kl_warmup, min_kl_weight=0.001)

    @property
    def n_obs_training(self):
        return self._n_obs_training

    @n_obs_training.setter
    def n_obs_training(self, n_obs: int):
        if n_obs is not None:
            if hasattr(self.module.model, 'n_obs'):
                self.module.model.n_obs = n_obs
            if hasattr(self.module.guide, 'n_obs'):
                self.module.guide.n_obs = n_obs
        self._n_obs_training = n_obs

class PyroTrainingPlan(LowLevelPyroTrainingPlan):
    pass

def validate_data_split(
    n_samples: int,
    train_size: float,
    validation_size: float | None=None,
    batch_size: int | None=None,
    drop_last: bool | int=False,
    train_size_is_none: bool | int=True,
):
    if train_size > 1.0 or train_size <= 0.0:
        raise ValueError('Invalid train_size. Must be: 0 < train_size <= 1')
    n_train = ceil(train_size * n_samples)
    if validation_size is None:
        n_val = n_samples - n_train
    elif validation_size >= 1.0 or validation_size < 0.0:
        raise ValueError('Invalid validation_size. Must be 0 <= validation_size < 1')
    elif train_size + validation_size > 1:
        raise ValueError('train_size + validation_size must be between 0 and 1')
    else:
        n_val = floor(n_samples * validation_size)
    if n_train == 0:
        raise ValueError('Empty train set')
    if batch_size is not None:
        num_of_cells = n_train % batch_size
        if (num_of_cells < 3 and num_of_cells > 0) and drop_last is False:
            if not train_size_is_none:
                warnings.warn(f'Last batch will have a small size of {num_of_cells} samples.', UserWarning, stacklevel=_data.warnings_stacklevel)
            else:
                n_train -= num_of_cells
                if n_val > 0:
                    n_val += num_of_cells
                    warnings.warn(f'{num_of_cells} cells moved from training set to validation set.', UserWarning, stacklevel=_data.warnings_stacklevel)
    return (n_train, n_val)

class DataSplitter(pl.LightningDataModule):
    data_loader_cls = _data.ClusterMapAnnDataLoader

    def __init__(
        self,
        adata_manager,
        train_size: float | None=None,
        validation_size: float | None=None,
        shuffle_set_split: bool=True,
        load_sparse_tensor: bool=False,
        pin_memory: bool=False,
        external_indexing=None,
        **kwargs,
    ):
        super().__init__()
        self.adata_manager = adata_manager
        self.train_size_is_none = not bool(train_size)
        self.train_size = 0.9 if self.train_size_is_none else float(train_size)
        self.validation_size = validation_size
        self.shuffle_set_split = shuffle_set_split
        self.load_sparse_tensor = load_sparse_tensor
        self.drop_last = kwargs.pop('drop_last', False)
        self.data_loader_kwargs = kwargs
        self.pin_memory = pin_memory
        self.external_indexing = external_indexing
        bs = self.data_loader_kwargs.get('batch_size', _data.batch_size)
        if self.external_indexing is not None:
            raise NotImplementedError('external_indexing not supported in ClusterMap DataSplitter')
        (self.n_train, self.n_val) = validate_data_split(self.adata_manager.adata.n_obs, self.train_size, self.validation_size, bs, self.drop_last, self.train_size_is_none)

    def setup(self, stage: str | None=None):
        n_train = self.n_train
        n_val = self.n_val
        indices = np.arange(self.adata_manager.adata.n_obs)
        if self.shuffle_set_split:
            random_state = np.random.RandomState(seed=_data.seed)
            indices = random_state.permutation(indices)
        self.val_idx = indices[:n_val]
        self.train_idx = indices[n_val:n_val + n_train]
        self.test_idx = indices[n_val + n_train:]

    def train_dataloader(self):
        return self.data_loader_cls(self.adata_manager, indices=self.train_idx, shuffle=True, drop_last=self.drop_last, load_sparse_tensor=self.load_sparse_tensor, pin_memory=self.pin_memory, **self.data_loader_kwargs)

    def val_dataloader(self):
        if len(self.val_idx) > 0:
            return self.data_loader_cls(self.adata_manager, indices=self.val_idx, shuffle=False, drop_last=False, load_sparse_tensor=self.load_sparse_tensor, pin_memory=self.pin_memory, **self.data_loader_kwargs)
        return None

    def test_dataloader(self):
        if len(self.test_idx) > 0:
            return self.data_loader_cls(self.adata_manager, indices=self.test_idx, shuffle=False, drop_last=False, load_sparse_tensor=self.load_sparse_tensor, pin_memory=self.pin_memory, **self.data_loader_kwargs)
        return None

    def on_after_batch_transfer(self, batch, dataloader_idx=0):
        if self.load_sparse_tensor:
            for (key, val) in batch.items():
                layout = val.layout if isinstance(val, torch.Tensor) else None
                if layout in (torch.sparse_csr, torch.sparse_csc):
                    batch[key] = val.to_dense()
        return batch

class _DeviceBackedDataset(Dataset):

    def __init__(self, tensor_dict: dict[str, torch.Tensor]):
        self.data = tensor_dict

    def __getitem__(self, idx: list[int]) -> dict[str, torch.Tensor]:
        return_dict = {}
        for (key, value) in self.data.items():
            return_dict[key] = value[idx]
        return return_dict

    def __len__(self):
        for (_, value) in self.data.items():
            return len(value)

class DeviceBackedDataSplitter(DataSplitter):

    def __init__(
        self,
        adata_manager,
        train_size: float | None=None,
        validation_size: float | None=None,
        accelerator: str='auto',
        device: int | str='auto',
        pin_memory: bool=False,
        shuffle: bool=False,
        shuffle_test_val: bool=False,
        batch_size: int | None=None,
        **kwargs,
    ):
        super().__init__(adata_manager=adata_manager, train_size=train_size, validation_size=validation_size, pin_memory=pin_memory, **kwargs)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.shuffle_test_val = shuffle_test_val
        (_, _, self.device) = parse_device_args(accelerator=accelerator, devices=device, return_device='torch')

    def setup(self, stage: str | None=None):
        super().setup()
        if self.shuffle is False:
            self.train_idx = np.sort(self.train_idx)
            self.val_idx = np.sort(self.val_idx) if len(self.val_idx) > 0 else self.val_idx
            self.test_idx = np.sort(self.test_idx) if len(self.test_idx) > 0 else self.test_idx
        self.train_tensor_dict = self._get_tensor_dict(self.train_idx, device=self.device)
        self.test_tensor_dict = self._get_tensor_dict(self.test_idx, device=self.device)
        self.val_tensor_dict = self._get_tensor_dict(self.val_idx, device=self.device)

    def _get_tensor_dict(self, indices, device):
        if indices is not None and len(indices) > 0:
            dl = _data.ClusterMapAnnDataLoader(self.adata_manager, indices=indices, batch_size=len(indices), shuffle=False, pin_memory=self.pin_memory, **self.data_loader_kwargs)
            tensor_dict = None
            for batch in dl:
                tensor_dict = batch
            for (k, v) in tensor_dict.items():
                tensor_dict[k] = v.to(device)
            return tensor_dict
        return None

    def _make_dataloader(self, tensor_dict: dict[str, torch.Tensor], shuffle):
        if tensor_dict is None:
            return None
        dataset = _DeviceBackedDataset(tensor_dict)
        bs = self.batch_size if self.batch_size is not None else len(dataset)
        sampler_cls = SequentialSampler if not shuffle else RandomSampler
        sampler = BatchSampler(sampler=sampler_cls(dataset), batch_size=bs, drop_last=False)
        return DataLoader(dataset, sampler=sampler, batch_size=None)

    def train_dataloader(self):
        return self._make_dataloader(self.train_tensor_dict, self.shuffle)

    def test_dataloader(self):
        return self._make_dataloader(self.test_tensor_dict, self.shuffle_test_val)

    def val_dataloader(self):
        return self._make_dataloader(self.val_tensor_dict, self.shuffle_test_val)

class EpochProgressBar(ProgressBar):
    """One tqdm bar with max_epochs steps, advancing once per completed epoch."""

    def __init__(self) -> None:
        super().__init__()
        self._pbar: tqdm | None = None
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def enable(self) -> None:
        self._enabled = True

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not self._enabled or not trainer.is_global_zero:
            return
        total = trainer.max_epochs
        if total is not None and total < 0:
            total = None
        self._pbar = tqdm(total=total, desc='Training', unit='epoch', file=sys.stdout, dynamic_ncols=True, leave=True, bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}')

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if self._pbar is None or not self._enabled:
            return
        self._pbar.update(1)
        try:
            postfix = self.get_metrics(trainer, pl_module)
        except Exception:
            postfix = {}
        self._pbar.set_postfix(postfix, refresh=True)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if self._pbar is not None:
            self._pbar.close()
            self._pbar = None

class TrainRunner:
    _trainer_cls = LightningTrainer

    def __init__(
        self,
        model,
        training_plan,
        data_splitter,
        max_epochs: int,
        accelerator: str='auto',
        devices: int | list | str='auto',
        early_stopping: bool=False,
        **trainer_kwargs,
    ):
        self.training_plan = training_plan
        self.data_splitter = data_splitter
        self.model = model
        (accelerator, lightning_devices, device) = parse_device_args(accelerator=accelerator, devices=devices, return_device='torch')
        self.accelerator = accelerator
        self.lightning_devices = lightning_devices
        self.device = device
        trainer_kwargs.pop('early_stopping', None)
        trainer_kwargs.pop('learning_rate_monitor', None)
        if trainer_kwargs.get('enable_progress_bar', None) is None:
            trainer_kwargs['enable_progress_bar'] = True
        cb = trainer_kwargs.get('callbacks')
        if cb is None:
            callbacks: list = []
        elif isinstance(cb, Callback):
            callbacks = [cb]
        else:
            callbacks = list(cb)
        if getattr(self.training_plan, 'reduce_lr_on_plateau', False):
            callbacks.append(LearningRateMonitor(logging_interval='epoch'))
        if early_stopping:
            callbacks.append(EarlyStopping(monitor='elbo_train', mode='min', patience=15, verbose=True, check_on_train_epoch_end=True, strict=False))
        enable_pbar = trainer_kwargs.get('enable_progress_bar', True)
        if enable_pbar and (not any((isinstance(c, ProgressBar) for c in callbacks))):
            callbacks.insert(0, EpochProgressBar())
        trainer_kwargs['callbacks'] = callbacks
        self.trainer = self._trainer_cls(max_epochs=max_epochs, accelerator=accelerator, devices=lightning_devices, **trainer_kwargs)
        if self.trainer.early_stopping_callback is not None:
            if type(data_splitter).__name__ == 'DataSplitter':
                if data_splitter.n_val == 0 and 'valid' in self.trainer.early_stopping_callback.monitor:
                    raise ValueError('Cant run Early Stopping with validation monitor with no validation set')
                if model.adata.n_obs - data_splitter.n_train - data_splitter.n_val and 'test' in self.trainer.early_stopping_callback.monitor:
                    raise ValueError('Cant run Early Stopping with test monitor with no test set')
        self.trainer._model = model

    def __call__(self):
        if hasattr(self.data_splitter, 'n_train'):
            self.training_plan.n_obs_training = self.data_splitter.n_train
        if hasattr(self.data_splitter, 'n_val'):
            self.training_plan.n_obs_validation = self.data_splitter.n_val
        try:
            self.trainer.fit(self.training_plan, self.data_splitter)
        except NameError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self._update_history()
        self.model.train_indices = getattr(self.data_splitter, 'train_idx', None)
        self.model.test_indices = getattr(self.data_splitter, 'test_idx', None)
        self.model.validation_indices = getattr(self.data_splitter, 'val_idx', None)
        self.model.module.eval()
        self.model.is_trained_ = True
        self.model.to_device(self.device)
        self.model.trainer = self.trainer

    def _update_history(self):
        if self.model.is_trained_ is True:
            if not isinstance(self.model.history_, dict):
                warnings.warn('Training history cannot be updated. Logger can be accessed from `model.trainer.logger`', UserWarning, stacklevel=_data.warnings_stacklevel)
                return
            new_history = self.trainer.logger.history
            for (key, val) in self.model.history_.items():
                if key not in new_history:
                    continue
                prev_len = len(val)
                new_len = len(new_history[key])
                index = np.arange(prev_len, prev_len + new_len)
                new_history[key].index = index
                self.model.history_[key] = pd.concat([val, new_history[key]])
                self.model.history_[key].index.name = val.index.name
        else:
            try:
                self.model.history_ = self.trainer.logger.history
            except AttributeError:
                self.model.history_ = None

class PyroJitGuideWarmup(Callback):

    def __init__(self, dataloader=None) -> None:
        super().__init__()
        self.dataloader = dataloader

    def on_train_start(self, trainer, pl_module):
        pyro_guide = pl_module.module.guide
        if self.dataloader is None:
            dl = trainer.datamodule.train_dataloader()
        else:
            dl = self.dataloader
        for tensors in dl:
            tens = {k: t.to(pl_module.device) for (k, t) in tensors.items()}
            (args, kwargs) = pl_module.module._get_fn_args_from_batch(tens)
            pyro_guide(*args, **kwargs)
            break

def get_max_epochs_heuristic(n_obs: int, epochs_cap: int=400, decay_at_n_obs: int=20000) -> int:
    max_epochs = min(round(decay_at_n_obs / n_obs * epochs_cap), epochs_cap)
    max_epochs = max(max_epochs, 1)
    if max_epochs == 1:
        warnings.warn('The default number of maximum epochs has been set to 1 due to the large number of observations. Pass in `max_epochs` to `train()` to override.', UserWarning, stacklevel=_data.warnings_stacklevel)
    return max_epochs

def track(
    sequence: Iterable,
    description: str='Working...',
    disable: bool=False,
    style: Literal['rich', 'tqdm'] | None='tqdm',
    **kwargs,
):
    if style is None:
        style = 'tqdm'
    if style not in ['rich', 'tqdm']:
        raise ValueError("style must be one of ['rich', 'tqdm']")
    if disable:
        return sequence
    if style == 'tqdm':
        return tqdm(sequence, desc=description, file=sys.stdout, **kwargs)
    return sequence

class PyroSviTrainMixin:
    _data_splitter_cls = DataSplitter
    _training_plan_cls = PyroTrainingPlan
    _train_runner_cls = TrainRunner

    def train(
        self,
        max_epochs: int | None=None,
        accelerator: str='auto',
        device: int | str='auto',
        train_size: float | None=None,
        validation_size: float | None=None,
        shuffle_set_split: bool=True,
        batch_size: int=128,
        early_stopping: bool=False,
        lr: float | None=None,
        training_plan: PyroTrainingPlan | None=None,
        datasplitter_kwargs: dict | None=None,
        plan_kwargs: dict | None=None,
        **trainer_kwargs,
    ):
        if max_epochs is None:
            max_epochs = get_max_epochs_heuristic(self.adata.n_obs, epochs_cap=1000)
        plan_kwargs = plan_kwargs if isinstance(plan_kwargs, dict) else {}
        if lr is not None and 'optim' not in plan_kwargs.keys():
            plan_kwargs.update({'optim_kwargs': {'lr': lr}})
        datasplitter_kwargs = datasplitter_kwargs or {}
        if batch_size is None:
            data_splitter = DeviceBackedDataSplitter(self.adata_manager, train_size=train_size, validation_size=validation_size, batch_size=batch_size, accelerator=accelerator, device=device, **datasplitter_kwargs)
        else:
            data_splitter = self._data_splitter_cls(self.adata_manager, train_size=train_size, validation_size=validation_size, shuffle_set_split=shuffle_set_split, batch_size=batch_size, **datasplitter_kwargs)
        if training_plan is None:
            training_plan = self._training_plan_cls(self.module, **plan_kwargs)
        early_stopping = bool(trainer_kwargs.pop('early_stopping', early_stopping))
        if 'callbacks' not in trainer_kwargs.keys():
            trainer_kwargs['callbacks'] = []
        trainer_kwargs['callbacks'].append(PyroJitGuideWarmup())
        runner = self._train_runner_cls(self, training_plan=training_plan, data_splitter=data_splitter, max_epochs=max_epochs, accelerator=accelerator, devices=device, early_stopping=early_stopping, **trainer_kwargs)
        return runner()

class PyroSampleMixin:

    @torch.inference_mode()
    def _get_one_posterior_sample(
        self,
        args,
        kwargs,
        model: PyroBaseModuleClass | None=None,
        return_sites: list | None=None,
        return_observed: bool=False,
        exclude_vars: list | None=None,
    ):
        if model is None:
            model = self.module.model
        if isinstance(self.module.guide, poutine.messenger.Messenger):
            sample = self.module.guide(*args, **kwargs)
            if return_sites is not None:
                sample = {k: v for (k, v) in sample.items() if k in return_sites}
            if exclude_vars is not None:
                sample = {k: v for (k, v) in sample.items() if k not in exclude_vars}
        else:
            guide_trace = poutine.trace(self.module.guide).get_trace(*args, **kwargs)
            model_trace = poutine.trace(poutine.replay(model, guide_trace)).get_trace(*args, **kwargs)
            sample = {name: site['value'] for (name, site) in model_trace.nodes.items() if site['type'] == 'sample' and (exclude_vars is None or name not in exclude_vars) and (return_sites is None or name in return_sites) and ((not site.get('is_observed', True) or return_observed) or site.get('infer', False).get('_deterministic', False)) and (not isinstance(site.get('fn', None), poutine.subsample_messenger._Subsample))}
        sample = {name: site.cpu().numpy() for (name, site) in sample.items()}
        return sample

    def _get_posterior_samples(
        self,
        args,
        kwargs,
        model: PyroBaseModuleClass | None=None,
        num_samples: int=1000,
        return_sites: list | None=None,
        exclude_vars: list | None=None,
        return_observed: bool=False,
        show_progress: bool=True,
    ):
        samples = self._get_one_posterior_sample(args, kwargs, return_sites=return_sites, return_observed=return_observed, exclude_vars=exclude_vars)
        samples = {k: [v] for (k, v) in samples.items()}
        for _ in track(range(1, num_samples), style='tqdm', description='Sampling global variables, sample: ', disable=not show_progress):
            samples_ = self._get_one_posterior_sample(args, kwargs, model=model, return_sites=return_sites, return_observed=return_observed)
            samples = {k: samples[k] + [samples_[k]] for k in samples.keys()}
        return {k: np.array(v) for (k, v) in samples.items()}

    def _get_return_sites(self, return_sites, valid_sites):
        if return_sites is not None:
            return_sites = np.array(return_sites)
            return_sites = return_sites[np.isin(return_sites, valid_sites)]
            if len(return_sites) == 0:
                return []
            else:
                return list(return_sites)
        else:
            return valid_sites

    def _get_obs_plate_sites(self, args: list, kwargs: dict, return_observed: bool=False):
        plate_name = self.module.list_obs_plate_vars['name']
        event_dim = self.module.list_obs_plate_vars.get('event_dim', 0)
        trace = poutine.trace(self.module.model).get_trace(*args, **kwargs)
        obs_plate = {}
        for (name, site) in trace.nodes.items():
            if not site['type'] == 'sample':
                continue
            if isinstance(site.get('fn', None), poutine.subsample_messenger._Subsample):
                continue
            if site.get('is_observed', True) and (not return_observed):
                if not site.get('infer', False).get('_deterministic', False):
                    continue
            batch_dim = np.where([f.name == plate_name for f in site['cond_indep_stack']])[0]
            if not batch_dim.size:
                continue
            obs_plate[name] = site['cond_indep_stack'][batch_dim[0]].dim - event_dim
        return obs_plate

    def _get_valid_sites(self, args: list, kwargs: dict, return_observed: bool=False):
        trace = poutine.trace(self.module.model).get_trace(*args, **kwargs)
        valid_sites = [name for (name, site) in trace.nodes.items() if site['type'] == 'sample' and ((not site.get('is_observed', True) or return_observed) or site.get('infer', False).get('_deterministic', False)) and (not isinstance(site.get('fn', None), poutine.subsample_messenger._Subsample))]
        return valid_sites

    def _posterior_samples_minibatch(
        self,
        adata: AnnData | None=None,
        input_dl: _data.ClusterMapAnnDataLoader | None=None,
        indices: np.ndarray | None=None,
        accelerator: str='auto',
        device: int | str='auto',
        batch_size: int | None=None,
        summary_frequency: int | None=None,
        summary_fun: dict[str, Callable] | None=None,
        return_samples: bool=False,
        **sample_kwargs,
    ):
        samples = {}
        results = {}
        if summary_fun is None:
            summary_fun = {'post_sample_means': np.mean, 'post_sample_stds': np.std, 'post_sample_q05': lambda x, axis: np.quantile(x, 0.05, axis=axis), 'post_sample_q95': lambda x, axis: np.quantile(x, 0.95, axis=axis)}
        if return_samples:
            summary_fun['posterior_samples'] = lambda x, axis: x
        (_, _, device) = parse_device_args(accelerator=accelerator, devices=device, return_device='torch', validate_single_device=True)
        batch_size = batch_size if batch_size is not None else _data.batch_size
        if input_dl is None:
            adata = self._validate_anndata(adata)
            if indices is None:
                indices = np.arange(adata.n_obs)
            batch_size = batch_size if batch_size is not None else _data.batch_size
            dl = self._make_data_loader(adata=adata, indices=indices, shuffle=False, batch_size=batch_size)
        else:
            dl = input_dl
        i = 0
        for tensor_dict in track(dl, style='tqdm', description='Sampling local variables, batch: '):
            (args, kwargs) = self.module._get_fn_args_from_batch(tensor_dict)
            args = [a.to(device) for a in args]
            kwargs = {k: v.to(device) if v is not None else v for (k, v) in kwargs.items()}
            self.to_device(device)
            if i == 0:
                return_observed = sample_kwargs.get('return_observed', False)
                obs_plate_sites = self._get_obs_plate_sites(args, kwargs, return_observed=return_observed)
                if len(obs_plate_sites) == 0:
                    break
                valid_sites = self._get_valid_sites(args, kwargs, return_observed=return_observed)
                obs_plate_sites = {k: v for (k, v) in obs_plate_sites.items() if k in valid_sites}
                sample_kwargs_obs_plate = sample_kwargs.copy()
                sample_kwargs_obs_plate['return_sites'] = self._get_return_sites(sample_kwargs['return_sites'], list(obs_plate_sites.keys()))
                sample_kwargs_obs_plate['show_progress'] = False
            if not sample_kwargs_obs_plate['return_sites']:
                break
            samples_ = self._get_posterior_samples(args, kwargs, **sample_kwargs_obs_plate)
            if samples == {}:
                samples = samples_
            else:
                samples_ = self._get_posterior_samples(args, kwargs, **sample_kwargs_obs_plate)
                samples = {k: np.array([np.concatenate([samples[k][j], samples_[k][j]], axis=obs_plate_sites[k]) for j in range(len(samples[k]))]) for k in samples.keys()}
            i += 1
            if summary_frequency is not None and i % summary_frequency == 0:
                for k in samples.keys():
                    if k in results.keys():
                        results[k] = {v: np.concatenate([results[k][v], fun(samples[k], axis=0)], axis=obs_plate_sites[k]) for (v, fun) in summary_fun.items()}
                    else:
                        results[k] = {v: fun(samples[k], axis=0) for (v, fun) in summary_fun.items()}
                samples = {}
        if samples:
            for k in samples.keys():
                if k in results.keys():
                    results[k] = {v: np.concatenate([results[k][v], fun(samples[k], axis=0)], axis=obs_plate_sites[k]) for (v, fun) in summary_fun.items()}
                else:
                    results[k] = {v: fun(samples[k], axis=0) for (v, fun) in summary_fun.items()}
        valid_sites = self._get_valid_sites(args, kwargs, return_observed=return_observed)
        valid_sites = [v for v in valid_sites if v not in obs_plate_sites.keys()]
        sample_kwargs['return_sites'] = self._get_return_sites(sample_kwargs['return_sites'], valid_sites)
        if sample_kwargs['return_sites']:
            global_samples = self._get_posterior_samples(args, kwargs, **sample_kwargs)
            global_samples = {k: v for (k, v) in global_samples.items() if k not in list(obs_plate_sites.keys())}
            for k in global_samples.keys():
                results[k] = {v: fun(global_samples[k], axis=0) for (v, fun) in summary_fun.items()}
        swapped_results = {v: {k: results[k][v] for k in results.keys()} for v in summary_fun.keys()}
        return swapped_results

    def sample_posterior(
        self,
        adata: AnnData | None=None,
        input_dl: _data.ClusterMapAnnDataLoader | None=None,
        indices: np.ndarray | None=None,
        num_samples: int=1000,
        return_sites: list | None=None,
        accelerator: str='auto',
        device: int | str='auto',
        batch_size: int | None=None,
        return_observed: bool=False,
        return_samples: bool=False,
        summary_frequency: int | None=None,
        summary_fun: dict[str, Callable] | None=None,
        **sample_kwargs,
    ):
        results = self._posterior_samples_minibatch(adata=adata, input_dl=input_dl, indices=indices, accelerator=accelerator, device=device, batch_size=batch_size, num_samples=num_samples, return_sites=return_sites, return_observed=return_observed, summary_fun=summary_fun, return_samples=return_samples, summary_frequency=summary_frequency, **sample_kwargs)
        return results
