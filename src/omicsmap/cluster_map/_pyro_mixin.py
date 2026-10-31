'OmicsMap pyro mixin utilities.'

from datetime import date
from functools import partial
from typing import Optional, Union
import numpy as np
import pandas as pd
import pyro
from pyro import poutine
import torch
from pyro.infer.autoguide import AutoNormal, init_to_feasible, init_to_mean
from ._data import ClusterMapAnnDataLoader
from ._pyro_train import parse_device_args
from .auto_amortised_normal_messenger import AutoAmortisedHierarchicalNormalMessenger

def init_to_value(site=None, values={}, init_fn=init_to_mean):
    if site is None:
        return partial(init_to_value, values=values)
    if site['name'] in values:
        return values[site['name']]
    else:
        return init_fn(site)

class AutoGuideMixinModule:
    """
    This mixin class provides methods for:

    - initialising standard AutoNormal guides
    - initialising amortised guides (AutoNormalEncoder)
    - initialising amortised guides with special additional inputs

    """

    def _create_autoguide(
        self,
        model,
        amortised,
        encoder_kwargs,
        data_transform,
        encoder_mode,
        init_loc_fn=init_to_mean(fallback=init_to_feasible),
        n_cat_list: list=[],
        encoder_instance=None,
        guide_class=AutoNormal,
        guide_kwargs: Optional[dict]=None,
    ):
        if guide_kwargs is None:
            guide_kwargs = dict()
        if not amortised:
            if getattr(model, 'discrete_variables', None) is not None:
                model = poutine.block(model, hide=model.discrete_variables)
            if issubclass(guide_class, poutine.messenger.Messenger):
                _guide = guide_class(model, init_loc_fn=init_loc_fn, **guide_kwargs)
            else:
                _guide = guide_class(model, init_loc_fn=init_loc_fn, **guide_kwargs, create_plates=self.model.create_plates)
        else:
            encoder_kwargs = encoder_kwargs if isinstance(encoder_kwargs, dict) else dict()
            n_hidden = encoder_kwargs['n_hidden'] if 'n_hidden' in encoder_kwargs.keys() else 200
            if data_transform is None:
                pass
            elif isinstance(data_transform, np.ndarray):
                self.register_buffer('gene_clusters', torch.tensor(data_transform.astype('float32')))
                n_in = model.n_vars + data_transform.shape[1]
                data_transform = self._data_transform_clusters()
            elif data_transform == 'log1p':
                data_transform = torch.log1p
                n_in = self.model.n_vars
            elif isinstance(data_transform, dict) and 'var_std' in list(data_transform.keys()) and ('var_mean' in list(data_transform.keys())):
                n_in = model.n_vars
                self.register_buffer('var_mean', torch.tensor(data_transform['var_mean'].astype('float32').reshape((1, n_in))))
                self.register_buffer('var_std', torch.tensor(data_transform['var_std'].astype('float32').reshape((1, n_in))))
                data_transform = self._data_transform_scale()
            else:
                data_transform = data_transform
                n_in = model.n_vars
            amortised_vars = model.list_obs_plate_vars()
            if len(amortised_vars['input']) >= 2:
                encoder_kwargs['n_cat_list'] = n_cat_list
            if data_transform is not None:
                amortised_vars['input_transform'][0] = data_transform
            if 'n_in' in amortised_vars.keys():
                n_in = amortised_vars['n_in']
            if getattr(model, 'discrete_variables', None) is not None:
                model = poutine.block(model, hide=model.discrete_variables)
            _guide = AutoAmortisedHierarchicalNormalMessenger(model, amortised_plate_sites=amortised_vars, n_in=n_in, n_hidden=n_hidden, encoder_kwargs=encoder_kwargs, encoder_mode=encoder_mode, encoder_instance=encoder_instance, init_loc_fn=init_loc_fn, **guide_kwargs)
        return _guide

    def _data_transform_clusters(self):

        def _data_transform(x):
            return torch.log1p(torch.cat([x, x @ self.gene_clusters], dim=1))
        return _data_transform

    def _data_transform_scale(self):

        def _data_transform(x):
            return x / self.var_std
        return _data_transform

class QuantileMixin:
    """
    This mixin class provides methods for:

    - computing median and quantiles of the posterior distribution using both direct and amortised inference

    """

    def _optim_param(
        self,
        lr: float=0.01,
        autoencoding_lr: float=None,
        clip_norm: float=200,
        module_names: list=['encoder', 'hidden2locs', 'hidden2scales'],
    ):

        def optim_param(module_name, param_name):
            if autoencoding_lr is not None and np.any([n in module_name + '.' + param_name for n in module_names]):
                return {'lr': autoencoding_lr, 'clip_norm': clip_norm}
            else:
                return {'lr': lr, 'clip_norm': clip_norm}
        return optim_param

    @torch.no_grad()
    def _posterior_quantile_minibatch(
        self,
        q: float=0.5,
        batch_size: int=2048,
        accelerator: str='auto',
        device: Union[int, str]='auto',
        use_median: bool=True,
        exclude_vars: list=None,
        data_loader_indices=None,
    ):
        """
        Compute median of the posterior distribution of each parameter, separating local (minibatch) variable
        and global variables, which is necessary when performing amortised inference.

        Note for developers: requires model class method which lists observation/minibatch plate
        variables (self.module.model.list_obs_plate_vars()).

        Parameters
        ----------
        q
            quantile to compute
        batch_size
            number of observations per batch
        use_gpu
            Bool, use gpu?
        use_median
            Bool, when q=0.5 use median rather than quantile method of the guide

        Returns
        -------
        dictionary {variable_name: posterior quantile}

        """
        (_, _, device) = parse_device_args(accelerator=accelerator, devices=device, return_device='torch', validate_single_device=True)
        self.module.eval()
        train_dl = ClusterMapAnnDataLoader(self.adata_manager, shuffle=False, batch_size=batch_size, indices=data_loader_indices)
        i = 0
        for tensor_dict in train_dl:
            (args, kwargs) = self.module._get_fn_args_from_batch(tensor_dict)
            args = [a.to(device) for a in args]
            kwargs = {k: v.to(device) for (k, v) in kwargs.items()}
            self.to_device(device)
            if i == 0:
                obs_plate_sites = self._get_obs_plate_sites(args, kwargs, return_observed=True)
                if len(obs_plate_sites) == 0:
                    break
                obs_plate_dim = list(obs_plate_sites.values())[0]
                if use_median and q == 0.5:
                    means = self.module.guide.median(*args, **kwargs)
                else:
                    means = self.module.guide.quantiles([q], *args, **kwargs)
                means = {k: means[k].cpu().numpy() for k in means.keys() if k in obs_plate_sites and k not in exclude_vars}
            else:
                if use_median and q == 0.5:
                    means_ = self.module.guide.median(*args, **kwargs)
                else:
                    means_ = self.module.guide.quantiles([q], *args, **kwargs)
                means_ = {k: means_[k].cpu().numpy() for k in means_.keys() if k in obs_plate_sites and k not in exclude_vars}
                means = {k: np.concatenate([means[k], means_[k]], axis=obs_plate_dim) for k in means.keys()}
            i += 1
        tensor_dict = next(iter(train_dl))
        (args, kwargs) = self.module._get_fn_args_from_batch(tensor_dict)
        args = [a.to(device) for a in args]
        kwargs = {k: v.to(device) for (k, v) in kwargs.items()}
        self.to_device(device)
        if use_median and q == 0.5:
            global_means = self.module.guide.median(*args, **kwargs)
        else:
            global_means = self.module.guide.quantiles([q], *args, **kwargs)
        global_means = {k: global_means[k].cpu().numpy() for k in global_means.keys() if k not in obs_plate_sites and k not in exclude_vars}
        for k in global_means.keys():
            means[k] = global_means[k]
        if not (use_median and q == 0.5) and (not isinstance(self.module.guide, AutoAmortisedHierarchicalNormalMessenger)):
            means = {k: means[k].squeeze(0) for k in means.keys()}
        self.module.to(device)
        return means

    @torch.no_grad()
    def _posterior_quantile(
        self,
        q: float=0.5,
        batch_size: int=None,
        accelerator: str='auto',
        device: Union[int, str]='auto',
        use_median: bool=True,
        exclude_vars: list=None,
        data_loader_indices=None,
    ):
        """
        Compute median of the posterior distribution of each parameter pyro models trained without amortised inference.

        Parameters
        ----------
        q
            Quantile to compute
        use_gpu
            Bool, use gpu?
        use_median
            Bool, when q=0.5 use median rather than quantile method of the guide

        Returns
        -------
        dictionary {variable_name: posterior quantile}

        """
        self.module.eval()
        (_, _, device) = parse_device_args(accelerator=accelerator, devices=device, return_device='torch', validate_single_device=True)
        if batch_size is None:
            batch_size = self.adata_manager.adata.n_obs
        train_dl = ClusterMapAnnDataLoader(self.adata_manager, shuffle=False, batch_size=batch_size, indices=data_loader_indices)
        tensor_dict = next(iter(train_dl))
        (args, kwargs) = self.module._get_fn_args_from_batch(tensor_dict)
        args = [a.to(device) for a in args]
        kwargs = {k: v.to(device) for (k, v) in kwargs.items()}
        self.to_device(device)
        if use_median and q == 0.5:
            means = self.module.guide.median(*args, **kwargs)
        else:
            means = self.module.guide.quantiles([q], *args, **kwargs)
        means = {k: means[k].cpu().detach().numpy() for k in means.keys() if k not in exclude_vars}
        if not (use_median and q == 0.5) and (not isinstance(self.module.guide, AutoAmortisedHierarchicalNormalMessenger)):
            means = {k: means[k].squeeze(0) for k in means.keys()}
        return means

    def posterior_quantile(self, exclude_vars: list=None, batch_size: int=None, **kwargs):
        """
        Compute median of the posterior distribution of each parameter.

        Parameters
        ----------
        q
            Quantile to compute
        use_gpu
            Bool, use gpu?
        use_median
            Bool, when q=0.5 use median rather than quantile method of the guide

        Returns
        -------

        """
        if exclude_vars is None:
            exclude_vars = []
        if kwargs is None:
            kwargs = dict()
        if isinstance(self.module.guide, AutoNormal):
            batch_size = None
        if batch_size is not None:
            return self._posterior_quantile_minibatch(exclude_vars=exclude_vars, batch_size=batch_size, **kwargs)
        else:
            return self._posterior_quantile(exclude_vars=exclude_vars, batch_size=batch_size, **kwargs)

class ExportMixin:
    """Posterior summaries and AnnData export (no plotting)."""

    def _export2adata(self, samples):
        """
        Export key model variables and samples

        Parameters
        ----------
        samples
            dictionary with posterior mean, 5%/95% quantiles, SD, samples, generated by ``.sample_posterior()``

        Returns
        -------
            Updated dictionary with additional details is saved to ``adata.uns['mod']``.
        """
        results = {'model_name': str(self.module.__class__.__name__), 'date': str(date.today()), 'factor_filter': list(getattr(self, 'factor_filter', [])), 'factor_names': list(self.factor_names_), 'var_names': self.adata.var_names.tolist(), 'obs_names': self.adata.obs_names.tolist(), 'post_sample_means': samples['post_sample_means'] if 'post_sample_means' in samples else None, 'post_sample_stds': samples['post_sample_stds'] if 'post_sample_stds' in samples else None}
        for (k, v) in samples.items():
            if k.startswith('post_sample_'):
                results[k] = v
        if type(self.factor_names_) is dict:
            results['factor_names'] = self.factor_names_
        return results

    def sample2df_obs(
        self,
        samples: dict,
        site_name: str='w_sf',
        summary_name: str='means',
        name_prefix: str='cell_abundance',
        factor_names_key: str='',
    ):
        """Export posterior distribution summary for observation-specific parameters
        (e.g. spatial cell abundance) as Pandas data frame
        (means, 5%/95% quantiles or sd of posterior distribution).

        Parameters
        ----------
        samples
            dictionary with posterior mean, 5%/95% quantiles, SD, samples, generated by ``.sample_posterior()``
        site_name
            name of the model parameter to be exported
        summary_name
            posterior distribution summary to return ['means', 'stds', 'q05', 'q95']
        name_prefix
            prefix to add to column names (f'{summary_name}{name_prefix}_{site_name}_{self\\.factor_names_}')

        Returns
        -------
        Pandas data frame corresponding to either means, 5%/95% quantiles or sd of the posterior distribution

        """
        if type(self.factor_names_) is dict:
            factor_names_ = self.factor_names_[factor_names_key]
        else:
            factor_names_ = self.factor_names_
        return pd.DataFrame(samples[f'post_sample_{summary_name}'].get(site_name, None), index=self.adata.obs_names, columns=[f'{summary_name}{name_prefix}_{site_name}_{i}' for i in factor_names_])

    def sample2df_vars(
        self,
        samples: dict,
        site_name: str='gene_factors',
        summary_name: str='means',
        name_prefix: str='',
        factor_names_key: str='',
    ):
        """Export posterior distribution summary for variable-specific parameters as Pandas data frame
        (means, 5%/95% quantiles or sd of posterior distribution).

        Parameters
        ----------
        samples
            dictionary with posterior mean, 5%/95% quantiles, SD, samples, generated by ``.sample_posterior()``
        site_name
            name of the model parameter to be exported
        summary_name
            posterior distribution summary to return ('means', 'stds', 'q05', 'q95')
        name_prefix
            prefix to add to column names (f'{summary_name}{name_prefix}_{site_name}_{self\\.factor_names_}')

        Returns
        -------
        Pandas data frame corresponding to either means, 5%/95% quantiles or sd of the posterior distribution

        """
        if type(self.factor_names_) is dict:
            factor_names_ = self.factor_names_[factor_names_key]
        else:
            factor_names_ = self.factor_names_
        site = samples[f'post_sample_{summary_name}'].get(site_name, None)
        return pd.DataFrame(site, columns=self.adata.var_names, index=[f'{summary_name}{name_prefix}_{site_name}_{i}' for i in factor_names_]).T
