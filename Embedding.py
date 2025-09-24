import math
import torch.nn as nn

class Embedding(nn.Module):
    """
    Token embedding scaled by sqrt(d_model)
    """
    def __init__(self, d_model: int, vocab: int):
        super().__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        # x: (batch_size, seq_len)
        return self.lut(x) * math.sqrt(self.d_model)