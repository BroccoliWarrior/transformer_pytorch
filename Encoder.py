import torch.nn as nn
import copy

class Encoder(nn.Module):
    def __init__(self, layer, N):
        super().__init__()

        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm = nn.LayerNorm(layer.d_model)

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        
        return self.norm(x)