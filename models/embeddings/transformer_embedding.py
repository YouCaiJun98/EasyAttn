import math
import torch.nn as nn

from models.embeddings.positional_encoding import PositionalEncoding
from models.embeddings.token_embeddings import TokenEmbedding


class TransformerEmbedding(nn.Module):
    """
    token embedding + positional encoding (sinusoid)
    positional encoding can give positional information to network
    """
    def __init__(self, vocab_size, d_model, max_len, drop_prob):
        super(TransformerEmbedding, self).__init__()
        self.d_model = d_model

        self.tok_emb = TokenEmbedding(vocab_size, d_model)
        self.pos_emb = PositionalEncoding(d_model, max_len)
        self.drop_out = nn.Dropout(p=drop_prob)

    def forward(self, x):
        tok_emb = self.tok_emb(x) * math.sqrt(self.d_model)
        pos_emb = self.pos_emb(x)
        return self.drop_out(tok_emb + pos_emb)

