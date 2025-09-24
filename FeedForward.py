import torch.nn as nn
import torch.nn.functional as F

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_hidden: int=2048, dropout: float=0.1):
        super().__init__()

        self.w1 = nn.Linear(d_model, d_hidden)
        self.w2 = nn.Linear(d_hidden, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return  self.w2(self.dropout(F.relu(self.w1(x))))