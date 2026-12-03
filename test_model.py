"""Sanity checks:  python -m pytest -q test_model.py"""
import torch

from data import EOS_ID, PAD_ID
from model import Seq2Seq


def make_model():
    return Seq2Seq(src_vocab=50, tgt_vocab=60, emb=32, hid=32, n_heads=4).eval()


def test_forward_shape():
    src = torch.tensor([[5, 6, 7, EOS_ID], [8, 9, EOS_ID, PAD_ID]])
    tgt = torch.tensor([[1, 4, 5, 6, EOS_ID], [1, 7, EOS_ID, PAD_ID, PAD_ID]])
    logits = make_model()(src, torch.tensor([4, 3]), tgt)
    assert logits.shape == (2, 4, 60)


def test_attention_is_a_distribution_per_head():
    ids, attn = make_model().translate(torch.tensor([[5, 6, 7, EOS_ID]]), max_len=6)
    assert attn.shape == (len(ids), 4, 4)
    assert torch.allclose(attn.sum(-1), torch.ones(len(ids), 4), atol=1e-5)
