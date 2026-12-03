"""Train the translation model:  python train.py --epochs 15 --limit 60000"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import (DATA_PATH, EOS_ID, PAD_ID, TranslationDataset, Vocab, collate,
                  download, load_pairs)
from model import Seq2Seq


def evaluate(model, loader, criterion, device):
    model.eval()
    total, batches = 0.0, 0
    with torch.no_grad():
        for src, lengths, tgt in loader:
            src, lengths, tgt = src.to(device), lengths.to(device), tgt.to(device)
            logits = model(src, lengths, tgt)
            total += criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)).item()
            batches += 1
    return total / batches


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=60000, help="max sentence pairs (>= 10000)")
    p.add_argument("--max-len", type=int, default=15)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hid", type=int, default=256)
    p.add_argument("--emb", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--out", default="checkpoints/model.pt")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    download()
    pairs = load_pairs(DATA_PATH, args.max_len, args.limit)
    assert len(pairs) >= 10000, "assignment requires at least 10,000 sentence pairs"
    n_val = max(500, len(pairs) // 20)
    train_pairs, val_pairs = pairs[n_val:], pairs[:n_val]
    print(f"{len(train_pairs)} train / {len(val_pairs)} validation pairs on {device}")

    src_vocab = Vocab.build([s for s, _ in train_pairs])
    tgt_vocab = Vocab.build([t for _, t in train_pairs])
    train_dl = DataLoader(TranslationDataset(train_pairs, src_vocab, tgt_vocab),
                          args.batch_size, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(TranslationDataset(val_pairs, src_vocab, tgt_vocab),
                        args.batch_size, collate_fn=collate)

    config = dict(src_vocab=len(src_vocab), tgt_vocab=len(tgt_vocab),
                  emb=args.emb, hid=args.hid, n_heads=args.heads)
    model = Seq2Seq(**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    best = float("inf")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for src, lengths, tgt in train_dl:
            src, lengths, tgt = src.to(device), lengths.to(device), tgt.to(device)
            logits = model(src, lengths, tgt)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item()
        val = evaluate(model, val_dl, criterion, device)
        scheduler.step(val)
        print(f"epoch {epoch:2d} | train {running / len(train_dl):.3f} | val {val:.3f}")
        if val < best:
            best = val
            torch.save({"config": config, "state": model.state_dict(),
                        "src_itos": src_vocab.itos, "tgt_itos": tgt_vocab.itos}, args.out)

    print(f"best val loss {best:.3f}; saved to {args.out}")


if __name__ == "__main__":
    main()
