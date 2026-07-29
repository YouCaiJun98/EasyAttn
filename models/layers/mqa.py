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
            score = score.masked_fill(mask == 0, -10000)

        # step 4. calculate attention
        attn = self.softmax(score)

        # step 5. attn @ V
        out = attn @ v

        return out


class SingleQueryMHA(nn.Module):
    def __init__(self, d_model, n_heads):
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attn = ScaledDotProductAttention()

    def forward(self, q, K, V, mask=None):
        # step 0. match the shape of q to that of K, V
        squeeze_q = False
        if len(q.size()) == 2:
            squeeze_q = True
            q = q.unsqueeze(1)

        # step 1. linear transform
        q, K, V = self.w_q(q), self.w_k(K), self.w_v(V)

        # step 2. split tensor by number of heads
        q, K, V = self.split(q), self.split(K), self.split(V)

        # step 3. go through scaled dot product attention
        out = self.attn(q, K, V, mask)

        # step 4. concate and linear transform
        out = self.concat(out)
        out = self.w_o(out)

        if squeeze_q:
            out = out.squeeze(1)

        return out


    def split(self, tensor):
        batch_size, seq_len, d_model = tensor.size()
        tensor = tensor.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        return tensor


    def concat(self, tensor):
        batch_size, n_heads, seq_len, d_k = tensor.size()
        tensor = tensor.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        return tensor


class IncrementalMHA(nn.Module):
    def __init__(self, d_model, n_heads):
        super(IncrementalMHA, self).__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attn = ScaledDotProductAttention()


    def forward(self, x, k_cache=None, v_cache=None, mask=None):
        x_squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(1)
            x_squeeze = True

        q, k, v = self.w_q(x), self.w_k(x), self.w_v(x)

        if k_cache is not None:
            k_cache = torch.cat([k_cache, k], dim=1)
        else:
            k_cache = k
        if v_cache is not None:
            v_cache = torch.cat([v_cache, v], dim=1)
        else:
            v_cache = v

        q, k, v = self.split(q), self.split(k_cache), self.split(v_cache)

        out = self.attn(q, k, v, mask)

        out = self.concat(out)

        out = self.w_o(out)

        if x_squeeze:
            out = out.squeeze(1)

        return out, k_cache, v_cache


    def split(self, tensor):
        batch_size, seq_len, d_model = tensor.size()
        tensor = tensor.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        return tensor


    def concat(self, tensor):
        batch_size, n_heads, seq_len, d_k = tensor.size()
        tensor = tensor.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        return tensor


class MultiQueryAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super(MultiQueryAttention, self).__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, self.d_k)
        self.w_v = nn.Linear(d_model, self.d_k)
        self.w_o = nn.Linear(d_model, d_model)

        self.attn = ScaledDotProductAttention()


    def forward(self, x, k_cache=None, v_cache=None, mask=None):
        x_squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(1)
            x_squeeze = True

        q, k, v = self.w_q(x), self.w_k(x), self.w_v(x)

        q = self.split(q)

        if k_cache is not None:
            k_cache = torch.cat([k_cache, k], dim=1)
        else:
            k_cache = k
        if v_cache is not None:
            v_cache = torch.cat([v_cache, v], dim=1)
        else:
            v_cache = v

        k_cache_ = k_cache.unsqueeze(1)
        v_cache_ = v_cache.unsqueeze(1)

        out = self.attn(q, k_cache_, v_cache_, mask)

        out = self.concat(out)

        out = self.w_o(out)

        if x_squeeze:
            out = out.squeeze(1)

        return out, k_cache, v_cache


    def split(self, tensor):
        batch_size, seq_len, d_model = tensor.size()
        tensor = tensor.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        return tensor


    def concat(self, tensor):
        batch_size, n_heads, seq_len, d_k = tensor.size()
        tensor = tensor.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        return tensor





