import math

import torch
import torch.nn as nn


class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super(ScaledDotProductAttention, self).__init__()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q, k, v, mask=None):
        d_k = k.size(-1)

        # step 1. transpose k
        k_t = k.transpose(-1, -2)

        # step 2. calculate score
        score = q @ k_t / math.sqrt(d_k)

        # step 3. apply mask
        if mask is not None:
            if mask.dim() == 4:
                mask = mask.unsqueeze(1)
            score = score.masked_fill(mask == 0, -10000)

        # step 4. calculate attention
        attn = self.softmax(score)

        # step 5. attn @ V
        out = attn @ v

        return out


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_groups):
        super(GroupedQueryAttention, self).__init__()
        assert n_heads % n_groups == 0
        assert d_model % n_heads == 0

        self.n_heads = n_heads
        self.d_model = d_model
        self.n_groups = n_groups
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, n_groups * self.d_k)
        self.w_v = nn.Linear(d_model, n_groups * self.d_k)
        self.w_o = nn.Linear(d_model, d_model)

        self.attn = ScaledDotProductAttention()


    def forward(self, x, k_cache=None, v_cache=None, mask=None):
        x_squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(1)
            x_squeeze = True

        q, k_, v_ = self.w_q(x), self.w_k(x), self.w_v(x)
        if k_cache is not None:
            k = torch.cat([k_cache, k_], dim=1)
        else:
            k = k_
        if v_cache is not None:
            v = torch.cat([v_cache, v_], dim=1)
        else:
            v = v_

        q_sp, k_sp, v_sp = self.split_q(q), self.split_kv(k), self.split_kv(v)

        out = self.attn(q_sp, k_sp, v_sp, mask)
        out = self.concat(out)

        out = self.w_o(out)


        if x_squeeze:
            out = out.squeeze(1)

        return out, k, v

    def split_q(self, tensor):
        batch_size, seq_len, d_model = tensor.size()
        heads_per_group = self.n_heads // self.n_groups
        # sequential grouping
        tensor = tensor.view(batch_size, seq_len, self.n_groups, heads_per_group, self.d_k).permute(0, 2, 3, 1, 4)

        return tensor

    def split_kv(self, tensor):
        batch_size, seq_len, d_tensor = tensor.size()
        tensor = tensor.view(batch_size, seq_len, self.n_groups, self.d_k).transpose(1, 2).unsqueeze(2)

        return tensor


    def concat(self, tensor):
        batch_size, n_groups, heads_per_group, seq_len, d_tensor = tensor.size()
        tensor = tensor.permute(0, 3, 1, 2, 4).contiguous().view(batch_size, seq_len, self.d_model)

        return tensor



