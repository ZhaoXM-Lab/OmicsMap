"""
Function to compute spatial weights for the neighborhood extensions.
"""

def spatial_weights(adata_sp, standardized, self_inclusion):
    import collections
    import sklearn
    import libpysal
    import numpy as np
    if not set(['spatial_connectivities', 'spatial_distances']).issubset(set(adata_sp.obsp.keys())):
        raise ValueError('Missing spatial neighborhood parameters. Run `pp_adatas()` with the spatial information stored in `spatial` in `adata_sp.obsm`.')
    if standardized:
        w = adata_sp.obsp['spatial_connectivities'].copy().toarray()
        g = sklearn.preprocessing.normalize(adata_sp.obsp['spatial_distances'], norm='l1', axis=1, copy=False).toarray()
        neighbors = collections.defaultdict()
        neighbor_weights = collections.defaultdict()
        for cell in range(w.shape[0]):
            neighbors[cell] = np.where(w[cell] != 0)[0]
            neighbor_weights[cell] = g[cell][np.where(g[cell] != 0)[0]]
        w = libpysal.weights.W(neighbors, neighbor_weights)
        spatial_weights = w.sparse.todense()
    else:
        spatial_weights = adata_sp.obsp['spatial_connectivities'].todense()
    if self_inclusion:
        spatial_weights += np.eye(spatial_weights.shape[0])
    return spatial_weights
import numpy as np
import scipy.sparse as sp

class PredKNNBuilder:

    def __init__(
        self,
        n_spots: int,
        gene_indices: np.ndarray,
        k: int=30,
        d_proj: int=64,
        metric: str='cosine',
        seed: int=0,
        sym: bool=True,
    ):
        """
        gene_indices: Selected gene indices relative to the columns of G_pred.
        metric: "cosine" or "l2", using the corresponding hnswlib metric names.
        """
        self.n_spots = n_spots
        self.gene_indices = np.asarray(gene_indices)
        self.k = int(k)
        self.d_proj = int(d_proj)
        self.metric = metric
        self.seed = seed
        self.sym = sym
        rng = np.random.RandomState(seed)
        self.R = rng.randn(len(self.gene_indices), self.d_proj).astype(np.float32) / np.sqrt(self.d_proj)
        self.backend = None
        try:
            import hnswlib
            self.backend = 'hnswlib'
        except Exception:
            try:
                import pynndescent
                self.backend = 'pynndescent'
            except Exception:
                self.backend = 'sklearn'

    def _project(self, G_pred_np: np.ndarray) -> np.ndarray:
        """
        G_pred_np: (n_spots, n_genes) float32
        return E: (n_spots, d_proj) float32
        """
        X = G_pred_np[:, self.gene_indices]
        E = X @ self.R
        if self.metric == 'cosine':
            norm = np.linalg.norm(E, axis=1, keepdims=True)
            norm[norm == 0] = 1.0
            E = E / norm
        return E.astype(np.float32, copy=False)

    def build(self, G_pred, return_indices=False):
        """
        G_pred: torch.Tensor or np.ndarray, shape=(spots, genes)
        return W_pred: csr (spots, spots)
        """
        if 'torch' in str(type(G_pred)):
            import torch
            if isinstance(G_pred, torch.Tensor):
                G_pred_np = G_pred.detach().float().cpu().numpy()
            else:
                G_pred_np = np.asarray(G_pred, dtype=np.float32)
        else:
            G_pred_np = np.asarray(G_pred, dtype=np.float32)
        E = self._project(G_pred_np)
        n = E.shape[0]
        k = self.k
        if self.backend == 'hnswlib':
            import hnswlib
            space = 'cosine' if self.metric == 'cosine' else 'l2'
            index = hnswlib.Index(space=space, dim=E.shape[1])
            index.init_index(max_elements=n, ef_construction=200, M=16, random_seed=self.seed)
            index.add_items(E, np.arange(n))
            index.set_ef(max(50, k * 3))
            (labels, _) = index.knn_query(E, k=k + 1)
            idx = labels[:, 1:]
        elif self.backend == 'pynndescent':
            from pynndescent import NNDescent
            metric = 'cosine' if self.metric == 'cosine' else 'euclidean'
            index = NNDescent(E, n_neighbors=k + 1, metric=metric, random_state=self.seed, low_memory=True)
            (idx, _) = index.neighbor_graph
            idx = idx[:, 1:]
        else:
            from sklearn.neighbors import NearestNeighbors
            metric = 'cosine' if self.metric == 'cosine' else 'euclidean'
            nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, algorithm='auto')
            nn.fit(E)
            (_, idx) = nn.kneighbors(E)
            idx = idx[:, 1:]
        rows = np.repeat(np.arange(n), k)
        cols = idx.reshape(-1)
        data = np.ones_like(cols, dtype=np.float32)
        W = sp.csr_matrix((data, (rows, cols)), shape=(n, n))
        if self.sym:
            W = W.maximum(W.T)
        if return_indices:
            return (W, idx)
        return W
