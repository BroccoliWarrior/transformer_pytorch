import copy
import torch
from torch import nn

from .Embedding import Embedding
from .PositionalEmbedding import PositionalEmbedding
from .MutiHeadAttention import MultiHeadedAttention
from .FeedForward import PositionwiseFeedForward
from .Normalization import EncoderLayer, DecoderLayer
from .Encoder import Encoder
from .Decoder import Decoder

class Generator(nn.Module):
    def __init__(self, d_model: int, vocab: int):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        return torch.log_softmax(self.proj(x), dim=-1)

class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1, max_len=5000, prenorm=True, device='cpu'):
        super().__init__()
        attn = MultiHeadedAttention(h, d_model, dropout)
        ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        encoder_layer = EncoderLayer(d_model, copy.deepcopy(attn), copy.deepcopy(ff), dropout, prenorm)
        decoder_layer = DecoderLayer(d_model, copy.deepcopy(attn), copy.deepcopy(attn), copy.deepcopy(ff), dropout, prenorm)

        self.encoder = Encoder(encoder_layer, N)
        self.decoder = Decoder(decoder_layer, N)
        self.src_embed = nn.Sequential(Embedding(d_model, src_vocab), PositionalEmbedding(d_model, max_len, device=device))
        self.tgt_embed = nn.Sequential(Embedding(d_model, tgt_vocab), PositionalEmbedding(d_model, max_len, device=device))
        self.generator = Generator(d_model, tgt_vocab)

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask, tgt_mask):
        memory = self.encode(src, src_mask)
        out = self.decode(memory, src_mask, tgt, tgt_mask)
        return self.generator(out)