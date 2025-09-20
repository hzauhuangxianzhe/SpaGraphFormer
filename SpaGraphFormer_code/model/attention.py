# SpaFormer/model/attention.py
import torch
import torch.nn as nn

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