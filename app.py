"""Lightweight Flask API + static front-end:  python app.py  (or gunicorn app:app)"""
import os
from functools import lru_cache

import torch
from flask import Flask, jsonify, request, send_from_directory

from data import EOS, EOS_ID, Vocab, tokenize
from model import Seq2Seq

CHECKPOINT = os.environ.get("CHECKPOINT", "checkpoints/model.pt")
MAX_SRC_TOKENS = 30

app = Flask(__name__, static_folder="static")
torch.set_num_threads(1)


@lru_cache(maxsize=1)
def load_model():
    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    model = Seq2Seq(**ckpt["config"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, Vocab(ckpt["src_itos"]), Vocab(ckpt["tgt_itos"])


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok")


@app.post("/api/translate")
def translate():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    tokens = tokenize(text)[:MAX_SRC_TOKENS]
    if not tokens:
        return jsonify(error="Please enter a sentence."), 400

    model, src_vocab, tgt_vocab = load_model()
    src = torch.tensor([src_vocab.encode(tokens) + [EOS_ID]])
    ids, attn = model.translate(src)              # attn: (T, heads, S)
    return jsonify(
        source=tokens + [EOS],
        target=tgt_vocab.decode(ids),
        n_heads=attn.size(1),
        attention=attn.permute(1, 0, 2).tolist(),  # [heads][target][source]
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
