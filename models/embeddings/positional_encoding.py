import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    """
    compute sinusoid encoding.
    """
    def __init__(self, d_model, max_len=512):
        """
        constructor of sinusoid encoding class

        :param d_model: dimension of model
        :param max_len: max sequence length
        :param device: hardware device setting
        """
        super(PositionalEncoding, self).__init__()

        # same size with input matrix (for adding with input matrix)
        pe = torch.zeros(max_len, d_model)

        # 1D => 2D unsqueeze to represent word's position
        pos = torch.arange(0, max_len).float().unsqueeze(dim=1)

        # i' means index of d_model (e.g. embedding size = 50, 'i' = [0,50))
        # "step=2" means 'i' multiplied with two (same with 2 * i)
        _2i = torch.arange(0, d_model, step=2).float()

        # compute positional encoding to consider positional information of words
        pe[:, 0::2] = torch.sin(pos / (10000 ** (_2i / d_model)))
        pe[:, 1::2] = torch.cos(pos / (10000 ** (_2i / d_model)))

        self.register_buffer("encoding", pe)

    def forward(self, x):
        # self.encoding
        # [max_len = 512, d_model = 512]

        batch_size, seq_len = x.size()
        # [batch_size = 128, seq_len = 30]

        # [seq_len = 30, d_model = 512]
        return self.encoding[:seq_len, :]





