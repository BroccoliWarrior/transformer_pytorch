# model/positional.py
import math
import torch
from torch import nn

class PositionalEmbedding(nn.Module):
    """
    Sinusoidal positional encoding (fixed, not learned).
    Produces tensor of shape (max_len, embed_size) and used via slicing for any seq_len.
    """
    def __init__(self, embed_size: int, max_len: int = 5000, device='cpu'):
        super().__init__()
        self.encoding = torch.zeros(max_len, embed_size, device=device)
        # create position indices (max_len, 1)
        pos = torch.arange(0, max_len, device=device).unsqueeze(1).float()
        # even indices 0,2,4,... (for sin); step=2 ensures we use half-length array
        _2i = torch.arange(0, embed_size, step=2, device=device).float()
        # compute sinusoidal values
        self.encoding[:, 0::2] = torch.sin(pos / (10000 ** (_2i / embed_size)))
        self.encoding[:, 1::2] = torch.cos(pos / (10000 ** (_2i / embed_size)))
        # not a parameter
        self.encoding.requires_grad = False

    def forward(self, x: torch.Tensor):
        # x: (batch, seq_len, embed_size)
        seq_len = x.size(1)
        return x + self.encoding[:seq_len, :].unsqueeze(0).to(x.dtype)
