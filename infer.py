import torch

from models.model.transformer import Transformer


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # transformer configuration
    d_model = 512
    n_head = 8
    d_ff = 2048
    n_layers = 6
    drop_prob = 0.1
    max_len = 512

    # special token
    SRC_PAD_IDX = 0
    TRG_PAD_IDX = 0
    TRG_SOS_IDX = 1
    TRG_EOS_IDX = 2

    # vocab size
    ENC_VOC_SIZE = 10000
    DEC_VOC_SIZE = 10000

    # model initialization
    model = Transformer(
        src_pad_idx=SRC_PAD_IDX,
        trg_pad_idx=TRG_PAD_IDX,
        trg_sos_idx=TRG_SOS_IDX,
        trg_eos_idx=TRG_EOS_IDX,
        enc_voc_size=ENC_VOC_SIZE,
        dec_voc_size=DEC_VOC_SIZE,
        d_model = d_model,
        n_head = n_head,
        max_len = max_len,
        d_ff = d_ff,
        n_layers = n_layers,
        drop_prob = drop_prob
    ).to(device)
    model.eval()

    import ipdb; ipdb.set_trace()
    # dummy input
    src_ids = [5, 17, 29, 301, 88, 2]
    src = torch.tensor([src_ids], dtype=torch.long, device=device)

    # inference
    pred = model.generate(
        src = src,
        max_len = 50,
        eos_idx = TRG_EOS_IDX
    )

    pred_ids = pred[0].tolist()

    print("Generated ids: ", pred_ids)

