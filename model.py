"""Bi-GRU encoder + GRU decoder with multi-head attention over encoder states."""
import math

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from data import EOS_ID, PAD_ID, SOS_ID


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention; the decoder state is the single query.

    Returns the context vector and the per-head weights so that each head
    can be inspected separately in the visualiser.
    """

    def __init__(self, hid: int, n_heads: int):
        super().__init__()
        assert hid % n_heads == 0, "hidden size must be divisible by n_heads"
        self.n_heads, self.d_k = n_heads, hid // n_heads
        self.q, self.k, self.v, self.o = (nn.Linear(hid, hid) for _ in range(4))

    def forward(self, query, memory, mask):
        # query (B, H), memory (B, S, H), mask (B, S) True = real token
        B, S, _ = memory.shape
        q = self.q(query).view(B, self.n_heads, self.d_k)
        k = self.k(memory).view(B, S, self.n_heads, self.d_k)
        v = self.v(memory).view(B, S, self.n_heads, self.d_k)
        scores = torch.einsum("bnd,bsnd->bns", q, k) / math.sqrt(self.d_k)
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
        weights = scores.softmax(dim=-1)                      # (B, heads, S)
        ctx = torch.einsum("bns,bsnd->bnd", weights, v).reshape(B, -1)
        return self.o(ctx), weights


class Encoder(nn.Module):
    def __init__(self, vocab: int, emb: int, hid: int, dropout: float):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD_ID)
        self.rnn = nn.GRU(emb, hid, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(2 * hid, hid)
        self.init_h = nn.Linear(2 * hid, hid)
        self.drop = nn.Dropout(dropout)

    def forward(self, src, lengths):
        packed = pack_padded_sequence(
            self.drop(self.emb(src)), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, h = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        h0 = torch.tanh(self.init_h(torch.cat([h[0], h[1]], dim=-1)))
        return self.proj(out), h0


class Decoder(nn.Module):
    def __init__(self, vocab: int, emb: int, hid: int, n_heads: int, dropout: float):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD_ID)
        self.cell = nn.GRUCell(emb + hid, hid)  # input feeding: previous context
        self.attn = MultiHeadAttention(hid, n_heads)
        self.out = nn.Sequential(nn.Linear(2 * hid, hid), nn.Tanh(), nn.Linear(hid, vocab))
        self.drop = nn.Dropout(dropout)

    def step(self, token, hidden, ctx, memory, mask):
        hidden = self.cell(torch.cat([self.drop(self.emb(token)), ctx], -1), hidden)
        ctx, weights = self.attn(hidden, memory, mask)
        return self.out(torch.cat([hidden, ctx], -1)), hidden, ctx, weights


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, emb=256, hid=256, n_heads=4, dropout=0.2):
        super().__init__()
        self.hid = hid
        self.encoder = Encoder(src_vocab, emb, hid, dropout)
        self.decoder = Decoder(tgt_vocab, emb, hid, n_heads, dropout)

    def forward(self, src, lengths, tgt):
        """Teacher-forced pass; returns logits for tgt[:, 1:]."""
        memory, hidden = self.encoder(src, lengths)
        mask = src != PAD_ID
        ctx = memory.new_zeros(src.size(0), self.hid)
        logits = []
        for t in range(tgt.size(1) - 1):
            out, hidden, ctx, _ = self.decoder.step(tgt[:, t], hidden, ctx, memory, mask)
            logits.append(out)
        return torch.stack(logits, dim=1)

    @torch.inference_mode()
    def translate(self, src, max_len=40):
        """Greedy decode one sentence. src: (1, S) ids including <eos>.

        Returns (token_ids, attention) with attention shaped (T, heads, S).
        """
        lengths = torch.tensor([src.size(1)])
        memory, hidden = self.encoder(src, lengths)
        mask = src != PAD_ID
        ctx = memory.new_zeros(1, self.hid)
        token = torch.tensor([SOS_ID], device=src.device)
        ids, attn = [], []
        for _ in range(max_len):
            logits, hidden, ctx, w = self.decoder.step(token, hidden, ctx, memory, mask)
            token = logits.argmax(-1)
            ids.append(token.item())
            attn.append(w[0])
            if ids[-1] == EOS_ID:
                break
        return ids, torch.stack(attn)
