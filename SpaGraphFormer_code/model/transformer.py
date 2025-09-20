# SpaFormer/model/transformer.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import SelfAttention

class TransformerEncoder(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, ff_hidden_dim, dropout):
        super(TransformerEncoder, self).__init__()
        self.self_attention = SelfAttention(input_dim, embed_dim, num_heads)
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, ff_hidden_dim)
        self.fc2 = nn.Linear(ff_hidden_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm2 = nn.LayerNorm(input_dim)

    def forward(self, x):
        attn_out = self.self_attention(x)
        x = self.layer_norm1(x + attn_out)  # 残差连接和层归一化

        ff_out = F.relu(self.fc1(x))        # 前馈网络
        ff_out = self.dropout(ff_out)
        ff_out = self.fc2(ff_out)
        out = self.layer_norm2(x + ff_out)  # 另一个残差连接和层归一化

        return out

class TransformerModel(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, ff_hidden_dim, num_layers, dropout):
        super(TransformerModel, self).__init__()
        self.layers = nn.ModuleList([
            TransformerEncoder(input_dim, embed_dim, num_heads, ff_hidden_dim, dropout)
            for _ in range(num_layers)
        ])
        self.output_layer = nn.Linear(input_dim, input_dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.output_layer(x)
        return x