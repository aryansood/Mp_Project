import math

import einops
import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    def forward(self, x):
        #x is [B, seq, embeddings]
        x = x.permute(1,0,2)
        x = x + self.pe[:x.size(0)]
        x = x.permute(1,0,2)
        return x

class MultiheadTemporalAttention(nn.Module):
    def __init__(self, emmded_in, emmded_out, num_heads):
        super(MultiheadTemporalAttention, self).__init__()
        self.W_Q = nn.Parameter(torch.zeros(15, num_heads, emmded_in, emmded_out))
        self.W_K = nn.Parameter(torch.zeros(15, num_heads, emmded_in, emmded_out))
        self.W_V = nn.Parameter(torch.zeros(15, num_heads, emmded_in, emmded_out))
        self.W_O = nn.Parameter(torch.zeros(15, num_heads, emmded_out, emmded_in))
        self.dim_mask = emmded_out
        torch.nn.init.xavier_normal_(self.W_Q)
        torch.nn.init.xavier_normal_(self.W_K)
        torch.nn.init.xavier_normal_(self.W_V)
        torch.nn.init.xavier_normal_(self.W_O)
    def forward(self, x):
        Q = einops.einsum(x, self.W_Q, 'b n t d, n h d o -> b n h t o')
        K = einops.einsum(x, self.W_K, 'b n t d, n h d o -> b n h t o')
        V = einops.einsum(x, self.W_V, 'b n t d, n h d o -> b n h t o')

        A = einops.einsum(Q, K, 'b n h t o, b n h k o-> b n h t k')
        A = A/(self.dim_mask ** 0.5)
        mask = torch.tril(torch.ones((A.shape[3], A.shape[3]))).to('cuda')
        mask = mask.unsqueeze(0).unsqueeze(0)
        mask = mask.masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, 0.0)

        #A = A+mask
        A = torch.softmax(A, dim=-1)

        Z = einops.einsum(V, A, 'b n h t o, b n h k t-> b n h k o') 

        Z_out = einops.einsum(Z, self.W_O, 'b n h t o, n h o d-> b n t d')

        return Z_out
    
class MultiheadSpatialAttention(nn.Module):
    def __init__(self, emmded_in, emmded_out, num_heads):
        super(MultiheadSpatialAttention, self).__init__()
        self.W_Q = nn.Parameter(torch.zeros(15, num_heads, emmded_in, emmded_out))
        self.W_K = nn.Parameter(torch.zeros(num_heads, emmded_in, emmded_out))
        self.W_V = nn.Parameter(torch.zeros(num_heads, emmded_in, emmded_out))
        self.W_O = nn.Parameter(torch.zeros(num_heads, emmded_out, emmded_in))
        self.dim_mask = emmded_out
        torch.nn.init.xavier_normal_(self.W_Q)
        torch.nn.init.xavier_normal_(self.W_K)
        torch.nn.init.xavier_normal_(self.W_V)
        torch.nn.init.xavier_normal_(self.W_O)
    def forward(self, x):
        Q = einops.einsum(x, self.W_Q, 'b n t d, t h d o -> b n h t o')
        K = einops.einsum(x, self.W_K, 'b n t d, h d o -> b n h t o')
        V = einops.einsum(x, self.W_V, 'b n t d, h d o -> b n h t o')

        A = einops.einsum(Q, K, 'b n h t o, b n h k o-> b n h t k')
        A = A/(self.dim_mask** 0.5)

        mask = torch.tril(torch.ones((A.shape[3], A.shape[3]))).to('cuda')
        mask = mask.unsqueeze(0).unsqueeze(0)
        mask = mask.masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, 0.0)

        #A = A+mask
        A = torch.softmax(A, dim=-1)

        Z = einops.einsum(V, A, 'b n h t o, b n h k t-> b n h k o') 

        Z_out = einops.einsum(Z, self.W_O, 'b n h t o, h o d-> b n t d' )

        return Z_out
    
class AttentionModel(nn.Module):
    def __init__(self, emded_dim, num_head, out_dim):
        super(AttentionModel, self).__init__()
        self.multi_temp_head = MultiheadTemporalAttention(128, 32, 4)
        self.multi_spat_head = MultiheadSpatialAttention(128, 32, 4)
        self.dropout_temp = nn.Dropout(0.1)
        self.dropout_spat = nn.Dropout(0.1)
        self.layer_norm_temp = nn.LayerNorm(emded_dim)
        self.layer_norm_spat = nn.LayerNorm(emded_dim)
        self.linear1 = nn.Linear(emded_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, emded_dim)
        self.dropout_mlp = nn.Dropout(0.1)
        self.layer_norm_mlp = nn.LayerNorm(emded_dim)
    def forward(self, x):
        x1 = self.multi_temp_head(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        x2 = self.multi_spat_head(x)

        x1 = self.dropout_temp(x1)
        x2 = self.dropout_spat(x2)

        x1 = x + x1
        x2 = x + x2

        x1 = self.layer_norm_temp(x1)
        x2 = self.layer_norm_spat(x2)

        x3 = x1 + x2

        x4 = self.linear1(x3)
        x4 = nn.functional.relu(x4)
        x4 = self.linear2(x4)
        x4 = self.dropout_mlp(x4)

        x5 = x3+x4
        out = self.layer_norm_mlp(x5)
        return out

class TransformerTemporalPos(nn.Module):
    def __init__(self, seq_len = 120):
        super(TransformerTemporalPos, self).__init__()
        self.linear_layer1 = nn.Parameter(torch.zeros(15, 9, 128))
        self.bias_layer1 = nn.Parameter(torch.zeros(15, 128))
        self.pos_encoder = PositionalEncoding(15*128, 0.1, 200)
        self.attention1 = AttentionModel(128, 4, 256)
        self.attention2 = AttentionModel(128, 4, 256)
        self.attention3 = AttentionModel(128, 4, 256)
        self.attention4 = AttentionModel(128, 4, 256)
        self.attention5 = AttentionModel(128, 4, 256)
        self.attention6 = AttentionModel(128, 4, 256)
        self.attention7 = AttentionModel(128, 4, 256)
        self.attention8 = AttentionModel(128, 4, 256)
        self.linear_final = nn.Linear(128, 9)
        torch.nn.init.xavier_normal_(self.linear_layer1)
    def forward(self, x):
        #x has shape [B, num_seq, 135] 
        x0 = x.view(x.shape[0], x.shape[1], 15, 9)
        x1 = torch.einsum('bsji,jie->bsje', x0, self.linear_layer1)+self.bias_layer1
        x1 = x1.reshape(x.shape[0], x.shape[1], 15*128)
        x2 = self.pos_encoder(x1)
        x2 = x2.view(x2.shape[0], x2.shape[1], 15, 128)
        x2 = self.attention1(x2)
        x2 = self.attention2(x2)
        x2 = self.attention3(x2)
        x2 = self.attention4(x2)
        x2 = self.attention5(x2)
        x2 = self.attention6(x2)
        x2 = self.attention7(x2)
        x2 = self.attention8(x2)
        x2 = self.linear_final(x2).reshape(x.shape[0], x.shape[1], 15*9)
        out = x+x2
        return out