# SpaFormer/model/gcn_transformer.py

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from .transformer import TransformerModel

class GCNTransformerModel(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, ff_hidden_dim, num_layers, dropout, num_clusters, device):
        super(GCNTransformerModel, self).__init__()
        self.gcn1 = GCNConv(input_dim, embed_dim)
        self.transformer = TransformerModel(embed_dim, embed_dim, num_heads, ff_hidden_dim, num_layers, dropout)
        self.cluster_layer = nn.Parameter(torch.Tensor(num_clusters, embed_dim))
        self.device = device
        nn.init.xavier_normal_(self.cluster_layer.data)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.gcn1(x.to(self.device), edge_index.to(self.device))
        x = self.transformer(x.unsqueeze(0)).squeeze(0)
        return x

    def target_distribution(self, q):
        """
        计算目标分布用于聚类优化
        """
        weight = q ** 2 / q.sum(0)
        return (weight.t() / weight.sum(1)).t()
    


class LinearTransformerModel(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, ff_hidden_dim, num_layers, dropout, num_clusters, device):
        super(LinearTransformerModel, self).__init__()
        self.linear1 = nn.Linear(input_dim, embed_dim)
        self.transformer = TransformerModel(embed_dim, embed_dim, num_heads, ff_hidden_dim, num_layers, dropout)
        self.cluster_layer = nn.Parameter(torch.Tensor(num_clusters, embed_dim))
        self.device = device
        nn.init.xavier_normal_(self.cluster_layer.data)

    def forward(self, data):
        x = data.x
        x = self.linear1(x.to(self.device))
        x = self.transformer(x.unsqueeze(0)).squeeze(0)
        return x

    def target_distribution(self, q):
        weight = q ** 2 / q.sum(0)
        return (weight.t() / weight.sum(1)).t()