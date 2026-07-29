import math

import torch
import torch.nn as nn


class ScaledDotProductAttention(nn.Module):
    """
    compute scale dot product attention

    Query : given sentence that we focused on (decoder)
    Key : every sentence to check relationship with Query(encoder)
    Value : every sentence same with Key (encoder)
    """
    def __init__(self):
        super(ScaledDotProductAttention, self).__init__()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q, k, v, mask=None):
        # the input dimension: [batch_size, head_num, seq_len, tensor_dim]
        batch_size, head_num, seq_len, d_k = k.size()

        # step 1. matmul(q, k_t) / sqrt(d_k)
        k_t = k.transpose(-1, -2)
        score = q @ k_t / math.sqrt(d_k)

        # step 2. apply mask
        if mask is not None:
            score = score.masked_fill(mask == 0, -10000)

        # step 3. softmax
        attn = self.softmax(score)

        # step 4. score @ V
        out = attn @ v

        return out, score


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super(MultiHeadAttention, self).__init__()
        self.n_head = n_head
        self.attention = ScaledDotProductAttention()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_concat = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        # step 1. linear transform
        q, k, v = self.w_q(q), self.w_k(k), self.w_v(v)

        # step 2. split tensor by number of heads
        q, k, v = self.split(q), self.split(k), self.split(v)

        # step 3. go through scaled dot product attention
        out, attn = self.attention(q, k, v, mask)

        # step 4. concate and linear transform
        out = self.concat(out)
        out = self.w_concat(out)
        return out

    def split(self, tensor):
        """
        split tensor by number of head

        :param tensor: [batch_size, length, d_model]
        :return: [batch_size, head, length, d_tensor]
        """
        batch_size, seq_len, d_model = tensor.size()

        d_tensor = d_model // self.n_head
        tensor = tensor.view(batch_size, seq_len, self.n_head, d_tensor).transpose(1, 2)

        return tensor

    def concat(self, tensor):
        """
        inverse function of self.split(tensor : torch.Tensor)

        :param tensor: [batch_size, head, length, d_tensor]
        :return: [batch_size, length, d_model]
        """
        batch_size, n_head, seq_len, d_tensor = tensor.size()
        d_model = n_head * d_tensor

        tensor = tensor.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return tensor
