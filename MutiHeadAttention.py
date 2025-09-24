import torch
from torch import nn
import torch.nn.functional as F
import math

class MutiHeadAttention(nn.Module):
    def __init__(self, heads :int, d_model: int, dropout: float=0.1):
        super(MutiHeadAttention, self).__init__()

        assert d_model % heads == 0

        self.heads = heads
        self.head_dim = d_model // heads
        self.d_model = d_model

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.shape(0)

        def project(x, linear):
            # (batch_size, seq_len, d_model) -> (batch_size, heads, seq_len, head_dim)
            return linear(x).view(batch_size, -1, self.heads, self.head_dim).transpose(1, 2)
        
        q = project(query, self.q_linear)
        k = project(query, self.k_linear)
        v = project(query, self.v_linear)

        if mask is not None:
            mask = mask.unsqueeze(1)    # (batch, 1, seq_q, seq_k)

        def attention(query, key, value, mask=None, dropout=None):
            """
            Scaled dot-product attention.
            query/key/value: (batch_size, heads, seq_len, head_dim)
            mask: broadcastable to (batch_size, heads, seq_q, seq_k) with True for allowed positions
            """
            head_dim = query.shape(-1)
            scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(head_dim)

            if mask is not None:
                scores = scores.masked_fill(mask == 0, float('-1e9'))

            p_atten = F.softmax(scores, dim=-1)

            if dropout is not None:
                p_atten = dropout(p_atten)

            return  torch.matmul(p_atten, value), p_atten
        
        
        x, attn = attention(q, k, v, mask=mask, dropout=self.dropout)

        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.heads*self.head_dim)

        return self.out_linear(x)