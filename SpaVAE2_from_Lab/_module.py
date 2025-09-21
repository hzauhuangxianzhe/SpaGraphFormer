# -*- coding: utf-8 -*-

from typing import Callable, Optional

import torch
from torch import nn
from torch.distributions import Normal
from torch.distributions import kl_divergence as kl


class Layer1(nn.Module):
    
    def __init__(
        self,
        n_in: int,
        n_out: int,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(n_in, n_out),
            nn.BatchNorm1d(n_out, momentum=0.01, eps=0.001),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
        )
    
    def forward(self, x):
        return self.network(x)


class Layer2(nn.Module):
    
    def __init__(
        self,
        n_in: int = 128,
        n_out: int = 10,
        var_eps: float = 1e-4,
        var_activation: Optional[Callable] = None,
    ):
        super().__init__()
        
        self.var_eps = var_eps
        self.mean_encoder = nn.Linear(n_in, n_out)
        self.var_encoder = nn.Linear(n_in, n_out)
        self.var_activation = torch.exp if var_activation is None else var_activation
        
    def forward(self, x):
        q_m = self.mean_encoder(x)
        q_v = self.var_activation(self.var_encoder(x)) + self.var_eps
        dist = Normal(q_m, q_v.sqrt())
        latent = dist.rsample()
        
        return dist, latent


class Layer3(nn.Module):
    
    def __init__(
        self,
        n_in: int,
        n_out: int,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(n_in, n_out),
            nn.BatchNorm1d(n_out, momentum=0.01, eps=0.001),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
        )
    
    def forward(self, x):
        return self.network(x)


class Layer4(nn.Module):
    
    def __init__(
        self,
        n_in: int,
        n_out: int,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(n_in, n_out),
            nn.ReLU(),
        )
    
    def forward(self, x):
        return self.network(x)


class LayerZ(nn.Module):
    
    def __init__(
        self,
        n_obs: int,
    ):
        super().__init__()
        
        self.Z = torch.nn.Parameter(1.0e-8 * torch.ones((n_obs, n_obs)))
        
    def forward(self, x):
        torch.diagonal(self.Z.data).fill_(0)
        return torch.matmul(nn.ReLU()(self.Z) , x)
    
    def getZ(self):
        torch.diagonal(self.Z.data).fill_(0)
        return nn.ReLU()(self.Z).detach().cpu().numpy()


class LayerV(nn.Module):
    
    def __init__(
        self,
        n_obs: int,
        ref_idx,
    ):
        super().__init__()
        
        self.ref_idx = ref_idx
        self.n_ref = ref_idx.shape[0]
        self.V = torch.nn.Parameter(1.0e-8 * torch.ones((n_obs, self.n_ref)))
        
    def forward(self, x, idx):
        self.V.data[self.ref_idx, range(self.n_ref)] = 0
        return torch.matmul(nn.ReLU()(torch.index_select(self.V, dim=0, index=idx)), x)
    
    def getV(self):
        self.V.data[self.ref_idx, range(self.n_ref)] = 0
        return nn.ReLU()(self.V).detach().cpu().numpy()


class VAE(nn.Module):
    
    def __init__(
        self,
        n_input: int,
        n_obs: int,
        n_batch: int,
        n_hidden: int = 128,
        n_latent: int = 10,
        dropout_rate: float = 0.1,
        var_activation: Optional[Callable] = None,
    ):
        super().__init__()
        
        self.n_batch = n_batch
        
        self.px_r = torch.nn.Parameter(torch.randn(n_input))
        
        self.layer1 = Layer1(
            n_in=n_input,
            n_out=n_hidden,
            dropout_rate=dropout_rate,
        )
        
        self.layer2 = Layer2(
            n_in=n_hidden,
            n_out=n_latent,
            var_activation=var_activation,
        )
        
        self.layer3 = Layer3(
            n_in=n_latent+n_batch,
            n_out=n_hidden,
            dropout_rate=dropout_rate,
        )
        
        self.layer4 = Layer4(
            n_in=n_hidden,
            n_out=n_input,
        )
        
        self.layerZ = LayerZ(
            n_obs=n_obs,
        )
        
    def inference(self, x):
        
        x1 = self.layer1(x)
        qz, z = self.layer2(x1)
        
        return dict(x1=x1, z=z, qz=qz)
    
    def generative(self, z, batch_index):
        
        if batch_index is None:
            x3 = self.layer3(z)
        else:
            x3 = self.layer3(torch.cat((z, batch_index), dim=-1))
        
        x4 = self.layer4(x3)
        
        pz = Normal(torch.zeros_like(z), torch.ones_like(z))
        
        return dict(x3=x3, x4=x4, pz=pz)
    
    def forward_Z(self, x1, batch_index):
        
        x1z = self.layerZ(x1)
        qz, z = self.layer2(x1z)
        
        if batch_index is None:
            x3 = self.layer3(z)
        else:
            x3 = self.layer3(torch.cat((z, batch_index), dim=-1))
        
        return dict(x1=x1z, z=z, qz=qz, x3=x3)
    
    def loss(
        self,
        x,
        inference_outputs,
        generative_outputs,
        Z_outputs,
        Z_weight,
    ):
        
        kl_divergence_z = kl(inference_outputs['qz'], generative_outputs['pz']).sum(dim=1)
        reconst_loss = torch.norm(x - generative_outputs['x4'])
        loss = (6 - 5 * Z_weight) * (torch.mean(kl_divergence_z) + reconst_loss)
        if Z_weight > 0.5:
            loss += Z_weight * torch.norm(inference_outputs['x1'] - Z_outputs['x1'])
            loss += Z_weight * torch.norm(inference_outputs['qz'].loc - Z_outputs['qz'].loc)
            # loss += Z_weight * torch.norm(inference_outputs['z'] - Z_outputs['z'])
            if self.n_batch == 0:
                loss += Z_weight * torch.norm(generative_outputs['x3'] - Z_outputs['x3'])
                
        return loss


class VAE_minibatch(nn.Module):
    
    def __init__(
        self,
        n_input: int,
        n_obs: int,
        n_batch: int,
        ref_idx,
        n_hidden: int = 128,
        n_latent: int = 10,
        dropout_rate: float = 0.1,
        var_activation: Optional[Callable] = None,
    ):
        super().__init__()
        
        self.n_batch = n_batch
        
        self.px_r = torch.nn.Parameter(torch.randn(n_input))
        
        self.layer1 = Layer1(
            n_in=n_input,
            n_out=n_hidden,
            dropout_rate=dropout_rate,
        )
        
        self.layer2 = Layer2(
            n_in=n_hidden,
            n_out=n_latent,
            var_activation=var_activation,
        )
        
        self.layer3 = Layer3(
            n_in=n_latent+n_batch,
            n_out=n_hidden,
            dropout_rate=dropout_rate,
        )
        
        self.layer4 = Layer4(
            n_in=n_hidden,
            n_out=n_input,
        )
        
        self.layerV = LayerV(
            n_obs=n_obs,
            ref_idx=ref_idx,
        )
        
    def inference(self, x):
        
        x1 = self.layer1(x)
        qz, z = self.layer2(x1)
        
        return dict(x1=x1, z=z, qz=qz)
    
    def generative(self, z, batch_index):
        
        if batch_index is None:
            x3 = self.layer3(z)
        else:
            x3 = self.layer3(torch.cat((z, batch_index), dim=-1))
        
        x4 = self.layer4(x3)
        
        pz = Normal(torch.zeros_like(z), torch.ones_like(z))
        
        return dict(x3=x3, x4=x4, pz=pz)
    
    def forward_V(self, x, idx, batch_index):
        
        x1 = self.layer1(x)
        x1v = self.layerV(x1, idx)
        qz, z = self.layer2(x1v)
        
        if batch_index is None:
            x3 = self.layer3(z)
        else:
            x3 = self.layer3(torch.cat((z, batch_index), dim=-1))
        
        return dict(x1=x1v, z=z, qz=qz, x3=x3)
    
    def loss(
        self,
        x,
        inference_outputs,
        generative_outputs,
        V_outputs,
        V_weight,
    ):
        
        kl_divergence_z = kl(inference_outputs['qz'], generative_outputs['pz']).sum(dim=1)
        reconst_loss = torch.norm(x - generative_outputs['x4'])
        loss = (6 - 5 * V_weight) * (torch.mean(kl_divergence_z) + reconst_loss)
        if V_weight > 0.5:
            loss += V_weight * torch.norm(inference_outputs['x1'] - V_outputs['x1'])
            loss += V_weight * torch.norm(inference_outputs['qz'].loc - V_outputs['qz'].loc)
            # loss += V_weight * torch.norm(inference_outputs['z'] - V_outputs['z'])
            if self.n_batch == 0:
                loss += V_weight * torch.norm(generative_outputs['x3'] - V_outputs['x3'])
                
        return loss