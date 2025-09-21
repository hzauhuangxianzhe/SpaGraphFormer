# -*- coding: utf-8 -*-

from typing import Optional, Tuple
from anndata import AnnData

import torch
import numpy as np
import pandas as pd
from scipy.sparse import issparse, csr_matrix

from tqdm import trange

from ._module import VAE
from ._vae_utils import one_hot


def _run_VAE(
    X: np.ndarray,
    n_epochs: int,
    n_batch: int,
    batch_index: Optional[np.ndarray],
    device: Optional[str],
    n_latent: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    
    if device is None or device == 'cuda':
        if torch.cuda.is_available():
          device = 'cuda'
        else:
          device = 'cpu'
    
    device = torch.device(device)
    
    data_X = torch.Tensor(X).to(device)
    if batch_index is not None:
        batch_index = one_hot(torch.Tensor(batch_index).to(device), n_batch)
    
    vae = VAE(
        n_input=data_X.shape[1],
        n_obs=data_X.shape[0],
        n_batch=n_batch,
        n_latent=n_latent,
    ).to(device)
    
    vae.train(mode=True)
    
    params = filter(lambda p: p.requires_grad, vae.parameters())
    optimizer = torch.optim.Adam(params, lr=1e-3, eps=0.01, weight_decay=1e-6)
    
    pbar = trange(n_epochs)
    
    for epoch in pbar:
        
        optimizer.zero_grad()
        
        inference_outputs = vae.inference(data_X)
        generative_outputs = vae.generative(inference_outputs['z'], batch_index)
        Z_outputs = vae.forward_Z(inference_outputs['x1'], batch_index)
        
        loss = vae.loss(data_X, inference_outputs, generative_outputs, Z_outputs, epoch/n_epochs)
        
        pbar.set_postfix_str(f'loss: {loss.item():.3e}')
        
        loss.backward()
        optimizer.step()
    
    vae.eval()
    
    with torch.no_grad():
        inference_outputs = vae.inference(data_X)
        generative_outputs = vae.generative(inference_outputs['z'], batch_index)
        qz = inference_outputs['qz'].loc.detach().cpu().numpy()
        x4 = generative_outputs['x4'].detach().cpu().numpy()
        Z = vae.layerZ.getZ()
    
    return qz, x4, Z


def run_VAE(
    adata: AnnData,
    n_epochs: int = 1000,
    batch_key: Optional[str] = None,
    device: Optional[str] = None,
    key_added: Optional[str] = None,
    n_latent: int = 10,
    copy: bool = False,
) -> Optional[AnnData]:
    
    adata = adata.copy() if copy else adata
    
    if batch_key is not None:
        batch_info = pd.Categorical(adata.obs[batch_key])
        n_batch = batch_info.categories.shape[0]
        batch_index = batch_info.codes.copy()
    else:
        n_batch = 0
        batch_index = None
    
    
    qz, x4, Z = _run_VAE(
        X=adata.X.toarray() if issparse(adata.X) else adata.X,
        n_epochs=n_epochs,
        n_batch=n_batch,
        batch_index=batch_index,
        device=device,
        n_latent=n_latent,
    )
    
    
    if key_added is None:
        key_added = 'Z'
        qz_key = 'qz'
        x4_key = 'x4'
        conns_key = 'Z'
        dists_key = 'Z'
    else:
        qz_key = key_added + '_qz'
        x4_key = key_added + '_x4'
        conns_key = key_added + '_Z'
        dists_key = key_added + '_Z'
    
    adata.uns[key_added] = {}
    
    neighbors_dict = adata.uns[key_added]
    
    neighbors_dict['connectivities_key'] = conns_key
    neighbors_dict['distances_key'] = dists_key
    
    neighbors_dict['params'] = {}
    neighbors_dict['params']['method'] = 'umap'
    
    adata.obsm[qz_key] = qz
    adata.layers[x4_key] = csr_matrix(x4)
    adata.obsp[conns_key] = csr_matrix(Z)
    
    return adata if copy else None