"""MultiNLI 1.0 data preparation and deterministic internal split."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re

import torch
from torch import Tensor

VERSION = "mnli-v1"
LABELS = ("entailment", "neutral", "contradiction")
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
PAD_ID = 0
UNK_ID = 1
SEP_ID = 2
BATCH_SIZE = 128
CALIB_ROWS = 2048
MAX_PREM = 60
MAX_HYP = 35
MAX_LEN = MAX_PREM + 1 + MAX_HYP
MAX_VOCAB = 25000
MIN_FREQ = 3

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\w\s]")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "with", "by", "as",
        "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that", "these",
        "those", "from", "into", "about", "there", "their", "they", "he", "she", "we", "you", "i",
        ".", ",", "!", "?", ";", ":", "-", "\"", "'", "(", ")",
    }
)
_NEGATION_WORDS = frozenset(
    {
        "not", "no", "never", "nothing", "nobody", "nowhere", "neither", "nor", "none",
        "cannot", "can't", "won't", "don't", "doesn't", "didn't", "isn't", "aren't",
        "wasn't", "weren't", "hasn't", "haven't", "hadn't", "wouldn't", "couldn't",
        "shouldn't", "mustn't", "n't",
    }
)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _has_negation(toks: list[str]) -> bool:
    return any(t in _NEGATION_WORDS or t.endswith("n't") for t in toks)


def _content_overlap(prem_toks: list[str], hyp_toks: list[str]) -> float:
    p_set = {t for t in prem_toks if t not in _STOPWORDS}
    h_set = {t for t in hyp_toks if t not in _STOPWORDS}
    if not h_set:
        return 0.0
    return len(p_set & h_set) / len(h_set)


@dataclass(frozen=True)
class MNLISplit:
    name: str
    tokens: Tensor
    valid_mask: Tensor
    seg_ids: Tensor
    prem_mask: Tensor
    hyp_mask: Tensor
    labels: Tensor
    high_overlap: Tensor
    neg_asym: Tensor
    genres: tuple[str, ...]


@dataclass(frozen=True)
class MNLIData:
    vocab_size: int
    max_len: int
    fit: MNLISplit
    internal_val: MNLISplit
    dev_matched: MNLISplit | None
    dev_mismatched: MNLISplit | None
    meta: dict


def _read_jsonl(path: Path) -> list[tuple[list[str], list[str], int, str]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            gl = obj.get("gold_label", "-")
            if gl not in LABEL_TO_ID:
                continue
            p_toks = tokenize(obj["sentence1"])
            h_toks = tokenize(obj["sentence2"])
            if not p_toks:
                p_toks = ["<empty>"]
            if not h_toks:
                h_toks = ["<empty>"]
            rows.append((p_toks, h_toks, LABEL_TO_ID[gl], obj.get("genre", "unknown")))
    return rows


def _encode_split(name: str, rows: list[tuple[list[str], list[str], int, str]], vocab: dict[str, int]) -> MNLISplit:
    n = len(rows)
    tokens = torch.zeros((n, MAX_LEN), dtype=torch.int64)
    valid_mask = torch.zeros((n, MAX_LEN), dtype=torch.bool)
    seg_ids = torch.zeros((n, MAX_LEN), dtype=torch.int64)
    prem_mask = torch.zeros((n, MAX_LEN), dtype=torch.bool)
    hyp_mask = torch.zeros((n, MAX_LEN), dtype=torch.bool)
    labels = torch.zeros((n,), dtype=torch.int64)
    high_overlap = torch.zeros((n,), dtype=torch.bool)
    neg_asym = torch.zeros((n,), dtype=torch.bool)
    genres: list[str] = []

    for i, (p_raw, h_raw, y, genre) in enumerate(rows):
        p = p_raw[:MAX_PREM]
        h = h_raw[:MAX_HYP]
        lp, lh = len(p), len(h)
        seq = [vocab.get(t, UNK_ID) for t in p] + [SEP_ID] + [vocab.get(t, UNK_ID) for t in h]
        length = len(seq)
        tokens[i, :length] = torch.tensor(seq, dtype=torch.int64)
        valid_mask[i, :length] = True
        prem_mask[i, :lp] = True
        seg_ids[i, lp + 1 : length] = 1
        hyp_mask[i, lp + 1 : length] = True
        labels[i] = y
        high_overlap[i] = _content_overlap(p_raw, h_raw) >= 0.50
        neg_asym[i] = _has_negation(p_raw) != _has_negation(h_raw)
        genres.append(genre)

    return MNLISplit(
        name=name,
        tokens=tokens,
        valid_mask=valid_mask,
        seg_ids=seg_ids,
        prem_mask=prem_mask,
        hyp_mask=hyp_mask,
        labels=labels,
        high_overlap=high_overlap,
        neg_asym=neg_asym,
        genres=tuple(genres),
    )


def load_mnli(
    data_dir: Path,
    *,
    val_size: int = 10000,
    split_seed: int = 202601,
    load_dev: bool = False,
) -> MNLIData:
    """Load MultiNLI 1.0 with deterministic stratified internal fit/val split."""
    data_dir = Path(data_dir)
    cache_dir = data_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_tag = f"v1_val{val_size}_s{split_seed}_dev{int(load_dev)}.pt"
    cache_path = cache_dir / cache_tag
    if cache_path.is_file():
        return torch.load(cache_path, weights_only=False)

    train_rows = _read_jsonl(data_dir / "multinli_1.0_train.jsonl")
    by_stratum: dict[tuple[str, int], list[int]] = {}
    for idx, (_, _, y, g) in enumerate(train_rows):
        by_stratum.setdefault((g, y), []).append(idx)

    rng = random.Random(split_seed)
    val_indices: set[int] = set()
    total_train = len(train_rows)
    for key in sorted(by_stratum):
        idxs = list(by_stratum[key])
        rng.shuffle(idxs)
        k = round(val_size * len(idxs) / total_train)
        val_indices.update(idxs[:k])

    fit_rows = [row for idx, row in enumerate(train_rows) if idx not in val_indices]
    val_rows = [row for idx, row in enumerate(train_rows) if idx in val_indices]

    counter: Counter[str] = Counter()
    for p_toks, h_toks, _, _ in fit_rows:
        counter.update(p_toks)
        counter.update(h_toks)
    vocab: dict[str, int] = {}
    next_id = 3
    for word, freq in counter.most_common():
        if freq < MIN_FREQ or next_id >= MAX_VOCAB:
            break
        vocab[word] = next_id
        next_id += 1
    vocab_size = next_id

    fit_split = _encode_split("fit", fit_rows, vocab)
    val_split = _encode_split("internal_val", val_rows, vocab)
    dev_m = _encode_split("dev_matched", _read_jsonl(data_dir / "multinli_1.0_dev_matched.jsonl"), vocab) if load_dev else None
    dev_mm = _encode_split("dev_mismatched", _read_jsonl(data_dir / "multinli_1.0_dev_mismatched.jsonl"), vocab) if load_dev else None
    data = MNLIData(
        vocab_size=vocab_size,
        max_len=MAX_LEN,
        fit=fit_split,
        internal_val=val_split,
        dev_matched=dev_m,
        dev_mismatched=dev_mm,
        meta={
            "n_fit": len(fit_rows),
            "n_internal_val": len(val_rows),
            "n_dev_matched": len(dev_m.labels) if dev_m is not None else None,
            "n_dev_mismatched": len(dev_mm.labels) if dev_mm is not None else None,
            "vocab_size": vocab_size,
            "max_len": MAX_LEN,
            "split_seed": split_seed,
        },
    )
    torch.save(data, cache_path)
    return data
