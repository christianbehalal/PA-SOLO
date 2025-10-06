import torch
from torch import nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=10000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])

class TinyTransformerSeq2Seq(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=4, ffn=1024, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.src_emb = nn.Embedding(vocab_size, d_model)
        self.tgt_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout)
        self.pos_dec = PositionalEncoding(d_model, dropout)
        self.tf = nn.Transformer(d_model, nhead, num_layers, num_layers, ffn, dropout, batch_first=True)
        self.proj = nn.Linear(d_model, vocab_size)
    def forward(self, src, tgt, src_pad=None, tgt_pad=None):
        src = self.pos_enc(self.src_emb(src) * (self.d_model ** 0.5))
        tgt = self.pos_dec(self.tgt_emb(tgt) * (self.d_model ** 0.5))
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)
        out = self.tf(src, tgt, tgt_mask=tgt_mask,
                      src_key_padding_mask=src_pad, tgt_key_padding_mask=tgt_pad)
        return self.proj(out)  # [B,T,V]
