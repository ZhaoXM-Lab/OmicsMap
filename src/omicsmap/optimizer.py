'Alternating optimization of cell-to-spot probabilities and feature associations. Masked softmax, losses, initialization and update order follow the original implementation.'

import numpy as np
import logging
import torch
from torch.nn.functional import softmax, cosine_similarity

class Mapper:
    """
    Cross-modality Mapper for OmicsMap:

        SP ≈ Map * SC * Link * PPI

    - SC: (n_cells, n_features) fixed single-cell feature matrix
    - SP: (n_spots, n_genes) target spatial expression matrix
    - association_prior: (n_features, n_genes) binary (0/1), allowed feature→gene links
    - Learn:
        Map_logits: (n_cells, n_spots) mapping logits, softmax over spots per cell → Map
        association_logits: logits for feature→gene links, turned into Link via masked softmax
    """

    def __init__(
        self,
        SC,
        SP,
        association_prior,
        d=None,
        d_source=None,
        Lambda_feat_cos=1.0,
        lambda_d=0,
        Lambda_spot_cos=0,
        lambda_r=0,
        lambda_l1=0,
        lambda_l2=0,
        lambda_moran=0,
        ct_encode=None,
        spatial_weights=None,
        device='cpu',
        adata_map=None,
        random_state=None,
        mode='cells',
        cluster_label=None,
        association_init=0.9,
        prior_ct=None,
        lambda_prior=0.0,
        prior_loss='kl',
        PPI_kernel=None,
        lambda_A_entropy=0.0,
        M_noise_sigma_max=0.0,
        prior_smooth_alpha_max=0.0,
        association_logits_init=None,
    ):
        self.device = device
        self.random_state = random_state
        self.SC = torch.tensor(SC, device=device, dtype=torch.float32)
        self.SP = torch.tensor(SP, device=device, dtype=torch.float32)
        self.association_prior = torch.tensor(association_prior, device=device, dtype=torch.float32)
        if self.SC.dim() != 2 or self.SP.dim() != 2 or self.association_prior.dim() != 2:
            raise ValueError('SC, SP, association_prior must all be 2D matrices.')
        (n_cells, n_features) = self.SC.shape
        (n_spots, n_genes) = self.SP.shape
        if self.association_prior.shape != (n_features, n_genes):
            raise ValueError(f'association_prior shape must be (n_features, n_genes)=({n_features},{n_genes}), but got {tuple(self.association_prior.shape)}')
        if PPI_kernel is not None:
            PPI_np = np.array(PPI_kernel, dtype='float32')
            if PPI_np.shape[0] != PPI_np.shape[1]:
                raise ValueError(f'PPI_kernel must be square, got {PPI_np.shape}')
            if PPI_np.shape[0] != self.SP.shape[1]:
                raise ValueError(f'PPI_kernel dimension {PPI_np.shape[0]} != #genes {self.SP.shape[1]}')
            self.PPI_kernel = torch.tensor(PPI_np, device=device, dtype=torch.float32)
        else:
            self.PPI_kernel = None
        self.lambda_d = lambda_d
        self.Lambda_feat_cos = Lambda_feat_cos
        self.Lambda_spot_cos = Lambda_spot_cos
        self.lambda_r = lambda_r
        self.lambda_l1 = lambda_l1
        self.lambda_l2 = lambda_l2
        self.lambda_moran = lambda_moran
        self.lambda_prior = 0.0 if lambda_prior is None else float(lambda_prior)
        self.prior_loss = str(prior_loss).lower() if prior_loss is not None else 'kl'
        self.prior_ct = None
        if prior_ct is not None and self.lambda_prior > 0:
            self.prior_ct = torch.as_tensor(prior_ct, device=device, dtype=torch.float32)
            if self.prior_ct.dim() != 2:
                raise ValueError('prior_ct must be a 2D matrix (n_spots, n_celltypes).')
            if self.prior_ct.shape[0] != self.SP.shape[0]:
                raise ValueError(f'prior_ct n_spots {self.prior_ct.shape[0]} != SP n_spots {self.SP.shape[0]}')
            if self.prior_loss not in {'kl', 'mse'}:
                raise ValueError("prior_loss must be one of {'kl','mse'}.")
            self._prior_kl_criterion = torch.nn.KLDivLoss(reduction='batchmean')
        self.lambda_A_entropy = 0.0 if lambda_A_entropy is None else float(lambda_A_entropy)
        self.M_noise_sigma_max = 0.0 if M_noise_sigma_max is None else float(M_noise_sigma_max)
        self.prior_smooth_alpha_max = 0.0 if prior_smooth_alpha_max is None else float(prior_smooth_alpha_max)
        self.target_density_enabled = d is not None
        if self.target_density_enabled:
            self.d = torch.tensor(d, device=device, dtype=torch.float32)
        self.source_density_enabled = d_source is not None
        if self.source_density_enabled:
            self.d_source = torch.tensor(d_source, device=device, dtype=torch.float32)
        self._density_criterion = torch.nn.KLDivLoss(reduction='sum')
        self.ct_encode = ct_encode
        if self.ct_encode is not None:
            self.ct_encode = torch.tensor(ct_encode, device=device, dtype=torch.float32)
        self.spatial_weights = spatial_weights
        if self.spatial_weights is not None:
            self.spatial_weights = torch.tensor(spatial_weights, device=device, dtype=torch.float32)
        self.moran_I_ref = self._spatial_moran_indicator(self.SP)
        if adata_map is None:
            if self.random_state is not None:
                np.random.seed(seed=self.random_state)
            Map0 = np.random.normal(0, 1, (n_cells, n_spots))
        else:
            raise NotImplementedError('Resume from adata_map is not implemented.')
        self.Map_logits = torch.tensor(Map0, device=device, requires_grad=True, dtype=torch.float32)
        association_init = float(association_init)
        if not 0.0 < association_init < 1.0:
            raise ValueError('association_init must be in (0,1), e.g. 0.9')
        if association_logits_init is not None:
            association_logits0 = np.asarray(association_logits_init, dtype=np.float32)
            if association_logits0.shape != self.association_prior.shape:
                raise ValueError(f'association_logits_init shape {association_logits0.shape} != association_prior shape {self.association_prior.shape}')
            self.association_logits = torch.tensor(association_logits0, device=device, requires_grad=True, dtype=torch.float32)
        else:
            if self.random_state is not None:
                np.random.seed(seed=self.random_state)
            association_logits0 = np.random.normal(0, 0.1, self.association_prior.shape).astype(np.float32)
            association_logits0[self.association_prior.cpu().numpy() == 0] = -10.0
            self.association_logits = torch.tensor(association_logits0, device=device, requires_grad=True, dtype=torch.float32)

    def _spatial_moran_indicator(self, SP):
        """Compute Moran's I for spatial expression matrix SP (n_spots, n_genes)."""
        if self.lambda_moran <= 0 or self.spatial_weights is None:
            return None
        W = self.spatial_weights
        z = SP - SP.mean(dim=0)
        moran_I = SP.shape[0] * z * (W @ z) / (z * z).sum(dim=0)
        return moran_I

    def _loss_fn(self, verbose=True, use_sc_knn=False, epoch=None, num_epochs=None):
        """
        Loss: SP_pred = Map_probs.T @ SC @ association_weights, optionally right-multiplied by PPI_kernel.
        Curriculum: epoch/num_epochs control Map noise decay and prior smoothing.
        """
        SP_target = self.SP
        SC = self.SC
        association_prior = self.association_prior
        association_logits_masked = self.association_logits.clone()
        association_logits_masked[association_prior == 0] = float('-inf')
        association_weights = softmax(association_logits_masked, dim=0)
        association_weights = association_weights * association_prior
        if self.M_noise_sigma_max > 0 and epoch is not None and (num_epochs is not None) and (num_epochs > 0):
            last_frac = 0.2
            progress = min(1.0, epoch / max(1, num_epochs - 1))
            progress = progress / (1.0 - last_frac) if progress < 1.0 - last_frac else 1.0
            sigma = self.M_noise_sigma_max * (1.0 - progress)
            Map_noisy = self.Map_logits + sigma * torch.randn_like(self.Map_logits, device=self.device, dtype=self.Map_logits.dtype)
            Map_probs = softmax(Map_noisy, dim=1)
        else:
            Map_probs = softmax(self.Map_logits, dim=1)
        Y_cell = torch.matmul(SC, association_weights)
        SP_pred = torch.matmul(Map_probs.t(), Y_cell)
        if self.PPI_kernel is not None:
            SP_pred = torch.matmul(SP_pred, self.PPI_kernel)
        gv_term = self.Lambda_feat_cos * cosine_similarity(SP_pred, SP_target, dim=0).mean()
        vg_term = self.Lambda_spot_cos * cosine_similarity(SP_pred, SP_target, dim=1).mean()
        expression_term = gv_term + vg_term
        main_loss = (gv_term / self.Lambda_feat_cos).tolist() if self.Lambda_feat_cos != 0 else np.nan
        vg_reg = (vg_term / self.Lambda_spot_cos).tolist() if self.Lambda_spot_cos != 0 else np.nan
        if self.target_density_enabled:
            if self.source_density_enabled:
                d_pred = torch.log(self.d_source @ Map_probs)
            else:
                d_pred = torch.log(Map_probs.sum(dim=0) / self.Map_logits.shape[0])
            density_term = self.lambda_d * self._density_criterion(d_pred, self.d)
            kl_reg = (density_term / self.lambda_d).tolist() if self.lambda_d != 0 else np.nan
        else:
            (density_term, kl_reg) = (0, np.nan)
        entropy_term = self.lambda_r * -(torch.log(Map_probs) * Map_probs).sum()
        entropy_reg = (entropy_term / self.lambda_r).tolist() if self.lambda_r != 0 else np.nan
        l1_term = self.lambda_l1 * self.Map_logits.abs().mean()
        l1_reg = (l1_term / self.lambda_l1).tolist() if self.lambda_l1 != 0 else np.nan
        l2_term = self.lambda_l2 * (self.Map_logits ** 2).mean()
        l2_reg = (l2_term / self.lambda_l2).tolist() if self.lambda_l2 != 0 else np.nan
        (prior_term, prior_reg) = (0, np.nan)
        if self.lambda_prior > 0 and self.prior_ct is not None:
            if self.ct_encode is None:
                raise ValueError('prior_ct is provided but ct_encode is None. Please pass ct_encode (one-hot cell->celltype) from model_utils.')
            P_pred = torch.matmul(Map_probs.t(), self.ct_encode)
            eps = 1e-08
            P_pred = P_pred / (P_pred.sum(dim=1, keepdim=True) + eps)
            P_prior_raw = self.prior_ct / (self.prior_ct.sum(dim=1, keepdim=True) + eps)
            if self.prior_smooth_alpha_max > 0 and epoch is not None and (num_epochs is not None) and (num_epochs > 0):
                last_frac = 0.2
                progress = min(1.0, epoch / max(1, num_epochs - 1))
                progress = progress / (1.0 - last_frac) if progress < 1.0 - last_frac else 1.0
                alpha = self.prior_smooth_alpha_max * (1.0 - progress)
                uniform = torch.ones_like(P_prior_raw, device=self.device) / P_prior_raw.shape[1]
                P_prior = (1.0 - alpha) * P_prior_raw + alpha * uniform
                P_prior = P_prior / (P_prior.sum(dim=1, keepdim=True) + eps)
            else:
                P_prior = P_prior_raw
            if self.prior_loss == 'kl':
                prior_term = self.lambda_prior * self._prior_kl_criterion(torch.log(P_pred + eps), P_prior)
            elif self.prior_loss == 'mse':
                prior_term = self.lambda_prior * ((P_pred - P_prior) ** 2).mean()
            prior_reg = (prior_term / self.lambda_prior).tolist() if self.lambda_prior != 0 else np.nan
        (A_entropy_term, A_entropy_reg) = (0, np.nan)
        if self.lambda_A_entropy > 0:
            eps = 1e-08
            association_weights_safe = association_weights + eps
            per_gene_entropy = -(association_weights * torch.log(association_weights_safe)).sum(dim=0)
            mean_entropy = per_gene_entropy.mean()
            A_entropy_term = self.lambda_A_entropy * mean_entropy
            A_entropy_reg = mean_entropy.item()
        (moran_term, moran_sim) = (0, np.nan)
        if self.lambda_moran > 0:
            moran_I_pred = self._spatial_moran_indicator(SP_pred)
            if moran_I_pred is not None and self.moran_I_ref is not None:
                moran_term = self.lambda_moran * cosine_similarity(self.moran_I_ref, moran_I_pred, dim=0).mean()
                moran_sim = (moran_term / self.lambda_moran).tolist()
        total_loss = -expression_term + density_term + entropy_term + l1_term + l2_term + prior_term + A_entropy_term - moran_term
        if verbose:
            term_numbers = [main_loss, vg_reg, kl_reg, entropy_reg, l1_reg, l2_reg, prior_reg, A_entropy_reg, moran_sim]
            term_names = ['Gene-voxel score', 'Voxel-gene score', 'Cell densities reg', 'Entropy reg', 'L1 reg', 'L2 reg', 'Prior celltype reg', 'A entropy (sparsity)', 'Moran score']
            d = dict(zip(term_names, term_numbers))
            clean_dict = {k: d[k] for k in d if not np.isnan(d[k])}
            msg = []
            for k in clean_dict:
                msg.append('{}: {:.3f}'.format(k, clean_dict[k]))
            print(str(msg).replace('[', '').replace(']', '').replace("'", ''))
        return (total_loss, main_loss, vg_reg, kl_reg, entropy_reg, prior_reg, A_entropy_reg, moran_sim)

    def train(
        self,
        num_epochs,
        learning_rate=0.1,
        print_each=100,
        val_each=None,
        learning_rate_M=None,
        learning_rate_A=None,
        update_A_each=1,
        M_steps=1,
        A_steps=1,
    ):
        """
        Alternating optimization:
        - Update Map_logits while freezing association_logits
        - Update association_logits while freezing Map_logits

        Returns:
            output: softmax(Map_logits, dim=1) as numpy (cells x spots)
            training_history: dict
        """
        if self.random_state is not None:
            torch.manual_seed(seed=self.random_state)
        if learning_rate_M is None:
            learning_rate_M = learning_rate
        if learning_rate_A is None:
            learning_rate_A = learning_rate
        opt_M = torch.optim.Adam([self.Map_logits], lr=learning_rate_M)
        opt_A = torch.optim.Adam([self.association_logits], lr=learning_rate_A)
        if print_each:
            logging.info(f'Printing scores every {print_each} epochs.')
        keys = ['total_loss', 'main_loss', 'vg_reg', 'kl_reg', 'entropy_reg', 'prior_reg', 'A_entropy_reg', 'moran_sim']
        training_history = {key: [] for key in keys}
        for t in range(num_epochs):
            verbose = print_each is not None and t % print_each == 0
            self.association_logits.requires_grad_(False)
            self.Map_logits.requires_grad_(True)
            for _ in range(M_steps):
                run_loss = self._loss_fn(verbose=verbose, use_sc_knn=False, epoch=t, num_epochs=num_epochs)
                loss = run_loss[0]
                if _ == 0:
                    training_history[keys[0]].append(loss.clone().detach().cpu().numpy())
                    for i in range(1, len(keys)):
                        training_history[keys[i]].append(run_loss[i])
                opt_M.zero_grad()
                loss.backward()
                opt_M.step()
            if update_A_each is not None and update_A_each > 0 and (t % update_A_each == 0):
                self.Map_logits.requires_grad_(False)
                self.association_logits.requires_grad_(True)
                for _ in range(A_steps):
                    run_loss_A = self._loss_fn(verbose=False, use_sc_knn=True, epoch=t, num_epochs=num_epochs)
                    loss_A = run_loss_A[0]
                    opt_A.zero_grad()
                    loss_A.backward()
                    opt_A.step()
        with torch.no_grad():
            output = softmax(self.Map_logits, dim=1).cpu().numpy()
            return (output, training_history)
