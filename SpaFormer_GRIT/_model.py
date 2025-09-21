import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads):
        super(SelfAttention, self).__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.query = nn.Linear(input_dim, embed_dim * num_heads, bias=False)
        self.key = nn.Linear(input_dim, embed_dim * num_heads, bias=False)
        self.value = nn.Linear(input_dim, embed_dim * num_heads, bias=False)
        self.fc_out = nn.Linear(embed_dim * num_heads, input_dim)

    def forward(self, x):
        B, N, C = x.shape
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(B, N, self.num_heads, self.embed_dim).permute(0, 2, 1, 3)
        K = K.view(B, N, self.num_heads, self.embed_dim).permute(0, 2, 1, 3)
        V = V.view(B, N, self.num_heads, self.embed_dim).permute(0, 2, 1, 3)

        attention = torch.matmul(Q, K.transpose(-2, -1)) / (self.embed_dim ** 0.5)
        attention = torch.softmax(attention, dim=-1)
        out = torch.matmul(attention, V)

        out = out.permute(0, 2, 1, 3).contiguous().view(B, N, self.embed_dim * self.num_heads)
        return self.fc_out(out)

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
        x = self.layer_norm1(x + attn_out)

        ff_out = F.relu(self.fc1(x))
        ff_out = self.dropout(ff_out)
        ff_out = self.fc2(ff_out)
        out = self.layer_norm2(x + ff_out)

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
    

class GCNTransformerModel(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, ff_hidden_dim, num_layers, dropout, num_clusters, output_dim):
        super(GCNTransformerModel, self).__init__()
        # 第一个线性层，将输入维度映射到嵌入维度
        self.linear1 = nn.Linear(input_dim, embed_dim)
        
        # Transformer 模块
        self.transformer = TransformerModel(embed_dim, embed_dim, num_heads, ff_hidden_dim, num_layers, dropout)
        
        # 新增的线性层，将嵌入维度映射到输出维度
        self.linear2 = nn.Linear(embed_dim, output_dim)
        
        # 聚类层参数，维度调整为 [num_clusters, output_dim]
        self.cluster_layer = nn.Parameter(torch.Tensor(num_clusters, output_dim))
        nn.init.xavier_normal_(self.cluster_layer.data)
    
    def forward(self, data):
        x = data.x
        x = self.linear1(x.to(device))            # 第一个线性层
        x = self.transformer(x.unsqueeze(0)).squeeze(0)  # Transformer 层
        x = self.linear2(x)                       # 新增的线性层
        return x
    
    def target_distribution(self, q):
        weight = q ** 2 / q.sum(0)
        return (weight.t() / weight.sum(1)).t()