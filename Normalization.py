import torch.nn as nn

class SublayerConnection(nn.Module):
    def __init__(self, d_model: int, dropout: float=0.1, prenorm: bool=True):
        super().__init__()

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.prenorm = prenorm

    def forward(self, x, sublayer):
        # sublayer: function accepting normalized x and returning same-shape tensor
        if self.prenorm:
            return x + self.dropout(sublayer(self.norm(x)))
        else:
            out = sublayer(x)
            return self.norm(x + self.dropout(out))
        
        
class EncoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, feed_forward, dropout=0.1, prenorm=True):
        super().__init__()

        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayers = nn.ModuleList([SublayerConnection(d_model, dropout, prenorm) for _ in range(2)])
        self.d_model = d_model

    def forward(self, x, src_mask):
        x = self.sublayers[0](x, lambda x_: self.self_attn(x_, x_, x_, src_mask))
        x = self.sublayers[1](x, self.feed_forward)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, src_attn, feed_forward, dropout=0.1, prenorm=True):
        super().__init__()
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayers = nn.ModuleList([SublayerConnection(d_model, dropout, prenorm) for _ in range(3)])
        self.d_model = d_model

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.sublayers[0](x, lambda x_: self.self_attn(x_, x_, x_, tgt_mask))
        x = self.sublayers[1](x, lambda x_: self.src_attn(x_, memory, memory, src_mask))
        x = self.sublayers[2](x, self.feed_forward)
        return x