import torch
import torch.nn as nn

from models.layers.layer_norm import LayerNorm
from models.layers.ffn import PositionwiseFeedForward
from models.layers.attention import MultiHeadAttention

class EncoderLayer(nn.Module):
    def __init__(self, d_model, d_ff, n_head, drop_prob):
        super(EncoderLayer, self).__init__()
        self.attention = MultiHeadAttention(d_model=d_model, n_head=n_head)
        self.norm1 = LayerNorm(d_model=d_model)
        self.dropout1 = nn.Dropout(p=drop_prob)

        self.ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff,
                                           drop_prob=drop_prob)
        self.norm2 = LayerNorm(d_model=d_model)
        self.dropout2 = nn.Dropout(p=drop_prob)

    def forward(self, x, src_mask=None):
        res = x
        # step 1. self attn
        x = self.attention(q=x, k=x, v=x, mask=src_mask)

        # step 2. dropout & add + norm
        x = self.dropout1(x)
        x = self.norm1(x + res)

        # step 3. FFN
        res = x
        x = self.ffn(x)

        # step 4. dropout & add + norm
        x = self.dropout2(x)
        x = self.norm2(x + res)

        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, d_ff, n_head, drop_prob):
        super(DecoderLayer, self).__init__()
        self.self_attention = MultiHeadAttention(d_model=d_model, n_head=n_head)
        self.norm1 = LayerNorm(d_model=d_model)
        self.dropout1 = nn.Dropout(p=drop_prob)

        self.enc_dec_attention = MultiHeadAttention(d_model=d_model, n_head=n_head)
        self.norm2 = LayerNorm(d_model=d_model)
        self.dropout2 = nn.Dropout(p=drop_prob)

        self.ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, drop_prob=drop_prob)
        self.norm3 = LayerNorm(d_model=d_model)
        self.dropout3 = nn.Dropout(p=drop_prob)

    def forward(self, dec, enc, trg_mask, src_mask):
        # step 1. compute self-attention
        res = dec
        dec = self.self_attention(q=dec, k=dec, v=dec, mask=trg_mask)

        # step 2. add and norm
        dec = self.dropout1(dec)
        dec = self.norm1(dec + res)

        if enc is not None:
            # step 3. compute encoder - decoder attention
            res = dec
            dec = self.enc_dec_attention(q=dec, k=enc, v=enc, mask=src_mask)

            # step 4. add and norm
            dec = self.dropout2(dec)
            dec = self.norm2(dec + res)

        # step 5. FFN
        res = dec
        dec = self.ffn(dec)

        # step 6. add and norm
        dec = self.dropout3(dec)
        out = self.norm3(dec + res)

        return out
