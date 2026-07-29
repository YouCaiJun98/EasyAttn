import torch
import torch.nn as nn

from models.blocks.transformer import EncoderLayer, DecoderLayer
from models.embeddings.transformer_embedding import TransformerEmbedding


class Encoder(nn.Module):
    def __init__(self, enc_voc_size, max_len, d_model, d_ff, n_head,
                 n_layers, drop_prob):
        super(Encoder, self).__init__()
        self.emb = TransformerEmbedding(d_model=d_model,
                                        max_len=max_len,
                                        vocab_size=enc_voc_size,
                                        drop_prob=drop_prob)

        self.layers = nn.ModuleList([
            EncoderLayer(d_model=d_model,
                         d_ff=d_ff,
                         n_head=n_head,
                         drop_prob=drop_prob)
            for _ in range(n_layers)
        ])


    def forward(self, x, src_mask=None):
        x = self.emb(x)

        for layer in self.layers:
            x = layer(x, src_mask)

        return x


class Decoder(nn.Module):
    def __init__(self, dec_voc_size, max_len, d_model, d_ff,
                 n_head, n_layers, drop_prob):
        super(Decoder, self).__init__()
        self.emb = TransformerEmbedding(d_model=d_model,
                                        vocab_size=dec_voc_size,
                                        max_len=max_len,
                                        drop_prob=drop_prob)

        self.layers = nn.ModuleList([
            DecoderLayer(d_model=d_model,
                         d_ff=d_ff,
                         n_head=n_head,
                         drop_prob=drop_prob)
            for _ in range(n_layers)
        ])

        self.linear = nn.Linear(d_model, dec_voc_size)

    def forward(self, trg, enc_out, trg_mask, src_mask):
        trg = self.emb(trg)

        for layer in self.layers:
            trg = layer(trg, enc_out, trg_mask, src_mask)

        output = self.linear(trg)

        return output


class Transformer(nn.Module):
    def __init__(self, src_pad_idx, trg_pad_idx, trg_sos_idx, trg_eos_idx,
                 enc_voc_size, dec_voc_size, d_model, n_head, max_len,
                 d_ff, n_layers, drop_prob):
        super(Transformer, self).__init__()
        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        self.trg_sos_idx = trg_sos_idx
        self.trg_eos_idx = trg_eos_idx

        self.encoder = Encoder(
            d_model = d_model,
            n_head = n_head,
            max_len = max_len,
            d_ff = d_ff,
            enc_voc_size = enc_voc_size,
            drop_prob = drop_prob,
            n_layers = n_layers
        )

        self.decoder = Decoder(
            d_model = d_model,
            n_head = n_head,
            max_len = max_len,
            d_ff = d_ff,
            dec_voc_size = dec_voc_size,
            drop_prob = drop_prob,
            n_layers = n_layers
        )


    def forward(self, src, trg):
        src_mask = self.make_src_mask(src)
        trg_mask = self.make_trg_mask(trg)
        enc_out = self.encoder(src, src_mask)
        output = self.decoder(trg, enc_out, trg_mask, src_mask)
        return output


    @torch.no_grad()
    def generate(self, src, max_len=50, eos_idx=None):
        if eos_idx is None:
            eos_idx = self.eos_idx

        self.eval()

        if src.dim() != 2:
            raise ValueError(f"src should have shape [B, src_len], got {src.shape}.")

        batch_size = src.size(0)
        device = src.device

        src_mask = self.make_src_mask(src)
        enc_out = self.encoder(src, src_mask)

        # initialize the decoder input: fill the batch with <sos>
        trg = torch.full(
            (batch_size, 1),
            self.trg_sos_idx,
            dtype=torch.long,
            device=device
        )

        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):

            trg_mask = self.make_trg_mask(trg)

            # out: [B, cur_len, d_model]
            out = self.decoder(trg, enc_out, trg_mask, src_mask)

            # next_token_logits: [B, d_model]
            next_token_logits = out[:, -1, :]

            # next_token: [B, 1]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            if eos_idx is not None:
                # stop the sentence with stop sign
                next_token = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(next_token, eos_idx),
                    next_token
                )

            trg = torch.cat([trg, next_token], dim=1)

            if eos_idx is not None:
                finished = finished | (next_token.squeeze(1) == eos_idx)
                if finished.all():
                    break

        return trg


    def make_src_mask(self, src):
        src_mask = (src != self.src_pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask


    def make_trg_mask(self, trg):
        trg_pad_mask = (trg != self.trg_pad_idx).unsqueeze(1).unsqueeze(2) # pad mask
        trg_len = trg.shape[1]
        trg_sub_mask = torch.tril(
            torch.ones(trg_len, trg_len, device=trg.device, dtype=torch.bool)
        ) # casual mask
        trg_mask = trg_pad_mask & trg_sub_mask
        return trg_mask
