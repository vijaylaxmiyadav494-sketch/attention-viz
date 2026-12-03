"""Data loading: download, tokenisation, vocabularies and batching."""
import io
import random
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = [PAD, SOS, EOS, UNK]
PAD_ID, SOS_ID, EOS_ID, UNK_ID = range(4)

# Tatoeba English-French pairs (tab separated: english, french, attribution).
DATA_URL = "https://www.manythings.org/anki/fra-eng.zip"
DATA_PATH = Path("data/fra.txt")


def tokenize(text: str) -> list[str]:
    """Lower-case and split into words and punctuation (unicode aware)."""
    return re.findall(r"\w+|[^\w\s]", text.lower())


class Vocab:
    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {t: i for i, t in enumerate(itos)}

    @classmethod
    def build(cls, sentences, min_freq: int = 2, max_size: int = 10000) -> "Vocab":
        counts = Counter(tok for s in sentences for tok in s)
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        return cls(SPECIALS + words)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.stoi.get(t, UNK_ID) for t in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.itos[i] for i in ids]

    def __len__(self) -> int:
        return len(self.itos)


def download(path: Path = DATA_PATH) -> None:
    """Fetch and unzip the Tatoeba corpus if it is not already on disk."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATA_URL} ...")
    with urllib.request.urlopen(DATA_URL) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    path.write_bytes(archive.read("fra.txt"))


def load_pairs(path: Path, max_len: int = 15, limit: int | None = None, seed: int = 0):
    """Return shuffled (source_tokens, target_tokens) pairs, English -> French."""
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) < 2:
            continue
        src, tgt = tokenize(cols[0]), tokenize(cols[1])
        if 0 < len(src) <= max_len and 0 < len(tgt) <= max_len:
            pairs.append((src, tgt))
    random.Random(seed).shuffle(pairs)
    return pairs[:limit] if limit else pairs


class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab: Vocab, tgt_vocab: Vocab):
        self.items = [
            (
                torch.tensor(src_vocab.encode(s) + [EOS_ID]),
                torch.tensor([SOS_ID] + tgt_vocab.encode(t) + [EOS_ID]),
            )
            for s, t in pairs
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    """Pad a batch; returns src, src_lengths, tgt."""
    src, tgt = zip(*batch)
    lengths = torch.tensor([len(s) for s in src])
    return (
        pad_sequence(src, batch_first=True, padding_value=PAD_ID),
        lengths,
        pad_sequence(tgt, batch_first=True, padding_value=PAD_ID),
    )
