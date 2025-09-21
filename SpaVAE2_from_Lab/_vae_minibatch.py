# -*- coding: utf-8 -*-

from typing import Optional, Tuple
from anndata import AnnData

import torch
import numpy as np
import pandas as pd
from scipy.sparse import issparse, lil_matrix, csr_matrix

from tqdm import trange

from ._module import VAE_minibatch
from ._vae_utils import one_hot


def _run_VAE_minibatch(
    X: np.ndarray,
    n_batch: int,
    batch_index: Optional[np.ndarray],
    ref_idx: np.ndarray,
    n_epochs: int,
    device: Optional[str],
) -> Tuple[np.ndarray, np.ndarray]:
    
    if device is None or device == "cuda":
        if torch.cuda.is_available():
          device = "cuda"
        else:
          device = "cpu"
    
    device = torch.device(device)
    
    data_X = torch.Tensor(X).to(device)
    if batch_index is not None:
        batch_index = one_hot(torch.Tensor(batch_index).to(device), n_batch)
    
    n_obs = data_X.shape[0]
    n_ref = ref_idx.shape[0]
    
    batch_size = n_ref
    num_batches = n_obs // batch_size
    batch_size_extra = n_obs % batch_size
    
    vae = VAE_minibatch(
        n_input=data_X.shape[1],
        n_obs=n_obs,
        n_batch=n_batch,
        ref_idx=ref_idx,
    ).to(device)
    
    vae.train(mode=True)
    
    params = filter(lambda p: p.requires_grad, vae.parameters())
    optimizer = torch.optim.Adam(params, lr=1e-3, eps=0.01, weight_decay=1e-6)
    
    pbar = trange(n_epochs)
    
    for epoch in pbar:
        
        n_perm = np.random.permutation(range(n_obs))
        
        loss_epoch = 0
        
        for batch_i in range(num_batches+1):
            
            if batch_i < num_batches:
                batch_idx = n_perm[(batch_i * batch_size):((batch_i+1) * batch_size)]
            elif batch_size_extra:
                batch_idx = n_perm[-batch_size:]
            else:
                break
            
            optimizer.zero_grad()
            
            batch_index_tmp = batch_index[batch_idx,:] if batch_index is not None else None
            inference_outputs = vae.inference(data_X[batch_idx,:])
            generative_outputs = vae.generative(inference_outputs['z'], batch_index_tmp)
            V_outputs = vae.forward_V(data_X[ref_idx,:], torch.from_numpy(batch_idx).to('cuda'), batch_index_tmp)
            
            loss = vae.loss(
                data_X[batch_idx,:],
                inference_outputs,
                generative_outputs,
                V_outputs,
                epoch/n_epochs,
            )
            
            loss_epoch += loss.item()
            
            loss.backward()
            optimizer.step()
        
        pbar.set_postfix_str(f'loss: {loss_epoch:.3e}')
        
    vae.eval()
    
    with torch.no_grad():
        inference_outputs = vae.inference(data_X)
        generative_outputs = vae.generative(inference_outputs['z'], batch_index)
        qz = inference_outputs['qz'].loc.detach().cpu().numpy()
        x4 = generative_outputs['x4'].detach().cpu().numpy()
        V = vae.layerV.getV()
    
    return qz, x4, V


def run_VAE_minibatch(
    adata: AnnData,
    n_epochs: int = 1000,
    batch_key: Optional[str] = None,
    device: Optional[str] = None,
    ref_key: Optional[str] = None,
    key_added: Optional[str] = None,
    copy: bool = False,
) -> Optional[AnnData]:
    
    adata = adata.copy() if copy else adata
    n_obs = adata.shape[0]
    
    if batch_key is not None:
        batch_info = pd.Categorical(adata.obs[batch_key])
        n_batch = batch_info.categories.shape[0]
        batch_index = batch_info.codes.copy()
    else:
        n_batch = 0
        batch_index = None
    
    if ref_key is None or ref_key == 'reference_centers':
        if 'reference_centers' not in adata.obs.columns:
            raise KeyError('No "reference_centers" in .obs')
        ref_idx = np.flatnonzero(adata.obs['reference_centers'])
    else:
        if ref_key not in adata.obs.columns:
            raise KeyError(f'No "{ref_key}" in .obs')
        ref_idx = np.flatnonzero(adata.obs[ref_key])
    
    
    qz, x4, V = _run_VAE_minibatch(
        X=adata.X.toarray() if issparse(adata.X) else adata.X,
        n_batch=n_batch,
        batch_index=batch_index,
        ref_idx=ref_idx,
        n_epochs=n_epochs,
        device=device,
    )
    
    Z = lil_matrix((n_obs, n_obs))
    Z[:, ref_idx] = V
    Z = Z.tocsr()
    
    
    if key_added is None:
        key_added = 'V'
        qz_key = 'qz'
        x4_key = 'x4'
        V_key = 'V'
        conns_key = 'V'
        dists_key = 'V'
    else:
        qz_key = key_added + '_qz'
        x4_key = key_added + '_x4'
        V_key = key_added + '_V'
        conns_key = key_added + '_V'
        dists_key = key_added + '_V'
    
    adata.uns[key_added] = {}
    
    neighbors_dict = adata.uns[key_added]
    
    neighbors_dict['connectivities_key'] = conns_key
    neighbors_dict['distances_key'] = dists_key
    
    neighbors_dict['params'] = {}
    neighbors_dict['params']['method'] = 'umap'
    
    adata.obsm[qz_key] = qz
    adata.layers[x4_key] = csr_matrix(x4)
    adata.obsm[V_key] = V
    adata.obsp[conns_key] = Z
    
    return adata if copy else None



















