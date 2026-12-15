"""Byte-level E1 corpus preparation and window definitions."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
from Common.ByteLM import (
    BATCH_SIZE,
    BOS_ID,
    BYTE_OFFSET,
    CALIB_WINDOWS,
    EOS_ID,
    PAD_ID,
    TARGET_STRIDE,
    VOCAB_SIZE,
    WINDOW_LEN,
    ByteLMSplit,
)
from torch import Tensor

VERSION = "e1-byte-lm-v1"

# Pre-registered strictly author-disjoint pre-1925 public-domain English corpus.
CORPUS_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("train", "austen_pride_1342", "Jane Austen (1813)", "https://raw.githubusercontent.com/GITenberg/Pride-and-Prejudice_1342/master/1342-0.txt"),
    ("train", "dickens_two_cities_98", "Charles Dickens (1859)", "https://raw.githubusercontent.com/GITenberg/A-Tale-of-Two-Cities_98/master/98-0.txt"),
    ("train", "stoker_dracula_345", "Bram Stoker (1897)", "https://raw.githubusercontent.com/GITenberg/Dracula_345/master/345.txt"),
    ("train", "defoe_crusoe_521", "Daniel Defoe (1719)", "https://raw.githubusercontent.com/GITenberg/The-Life-and-Adventures-of-Robinson-Crusoe_521/master/521-0.txt"),
    ("train", "twain_huck_76", "Mark Twain (1884)", "https://raw.githubusercontent.com/GITenberg/Adventures-of-Huckleberry-Finn_76/master/76-0.txt"),
    ("train", "swift_gulliver_829", "Jonathan Swift (1726)", "https://raw.githubusercontent.com/GITenberg/Gulliver-s-Travels_829/master/829-0.txt"),
    ("train", "hawthorne_scarlet_25344", "Nathaniel Hawthorne (1850)", "https://raw.githubusercontent.com/GITenberg/The-Scarlet-Letter_25344/master/25344-0.txt"),
    ("train", "shelley_frankenstein_84", "Mary Shelley (1818)", "https://raw.githubusercontent.com/GITenberg/Frankenstein_84/master/84-0.txt"),
    ("train", "verne_80days_103", "Jules Verne PD tr. (1872)", "https://raw.githubusercontent.com/GITenberg/Around-the-World-in-80-Days_103/master/103.txt"),
    ("train", "conrad_darkness_219", "Joseph Conrad (1899)", "https://raw.githubusercontent.com/GITenberg/Heart-of-Darkness_219/master/219-0.txt"),
    ("train", "carroll_alice_11", "Lewis Carroll (1865)", "https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/master/11-0.txt"),
    ("internal_val", "doyle_sherlock_1661", "Arthur Conan Doyle (1892)", "https://raw.githubusercontent.com/GITenberg/The-Adventures-of-Sherlock-Holmes_1661/master/1661.txt"),
    ("internal_val", "stevenson_treasure_120", "Robert Louis Stevenson (1883)", "https://raw.githubusercontent.com/GITenberg/Treasure-Island_120/master/120-0.txt"),
    ("internal_val", "james_turn_screw_209", "Henry James (1898)", "https://raw.githubusercontent.com/GITenberg/The-Turn-of-the-Screw_209/master/209-0.txt"),
    ("heldout_test", "wilde_dorian_174", "Oscar Wilde (1890)", "https://raw.githubusercontent.com/GITenberg/The-Picture-of-Dorian-Gray_174/master/174.txt"),
    ("heldout_test", "wells_war_worlds_36", "H. G. Wells (1898)", "https://raw.githubusercontent.com/GITenberg/The-War-of-the-Worlds_36/master/36-0.txt"),
    ("heldout_test", "london_call_wild_215", "Jack London (1903)", "https://raw.githubusercontent.com/GITenberg/The-Call-of-the-Wild_215/master/215-0.txt"),
)

_START_RE = re.compile(r"\*\*\*\s*START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)
_END_RE = re.compile(r"\*\*\*\s*END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*", re.IGNORECASE | re.DOTALL)


def strip_gutenberg(raw_text: str) -> str:
    """Deterministically strip Gutenberg boilerplate and normalize line endings."""
    text = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    m_start = _START_RE.search(text)
    if m_start:
        text = text[m_start.end() :]
    m_end = _END_RE.search(text)
    if m_end:
        text = text[: m_end.start()]
    return text.strip()


def encode_document_windows(
    raw_bytes: bytes,
    *,
    window_len: int = WINDOW_LEN,
    stride: int = TARGET_STRIDE,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Encode one document into overlapping-context, non-overlapping-target windows."""
    if window_len < stride or stride < 1:
        raise ValueError("window_len must be >= stride >= 1")
    stream = [BOS_ID] + [b + BYTE_OFFSET for b in raw_bytes] + [EOS_ID]
    n_targets = len(stream) - 1
    left_ctx = window_len - stride

    inputs_list = []
    targets_list = []
    valid_list = []
    tmask_list = []

    k = 0
    while True:
        a = stride * k + 1
        if a > n_targets:
            break
        b_incl = min(stride * (k + 1), n_targets)
        inp_start = max(0, stride * k - left_ctx)
        inp_seq = stream[inp_start:b_incl]
        tgt_seq = stream[inp_start + 1 : b_incl + 1]
        length = len(inp_seq)
        if length > window_len:
            raise AssertionError(f"window length {length} exceeds {window_len}")

        inp_row = [PAD_ID] * window_len
        tgt_row = [PAD_ID] * window_len
        val_row = [False] * window_len
        tmk_row = [False] * window_len

        score_from = (a - 1) - inp_start
        for p in range(length):
            inp_row[p] = inp_seq[p]
            tgt_row[p] = tgt_seq[p]
            val_row[p] = True
            if p >= score_from:
                tmk_row[p] = True

        inputs_list.append(inp_row)
        targets_list.append(tgt_row)
        valid_list.append(val_row)
        tmask_list.append(tmk_row)
        k += 1

    return (
        torch.tensor(inputs_list, dtype=torch.int64),
        torch.tensor(targets_list, dtype=torch.int64),
        torch.tensor(valid_list, dtype=torch.bool),
        torch.tensor(tmask_list, dtype=torch.bool),
    )


@dataclass(frozen=True)
class E1Data:
    train: ByteLMSplit
    internal_val: ByteLMSplit
    heldout_test: ByteLMSplit | None
    unigram_log_probs: Tensor
    manifest: dict


def prepare_corpus(data_dir: Path, *, load_test: bool = False) -> E1Data:
    """Download/verify the 17-author corpus and build E1 window tensors."""
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / f"e1_windows_test{int(load_test)}.pt"
    if cache_path.is_file():
        return torch.load(cache_path, weights_only=False)

    manifest_works = []
    splits_data: dict[str, list[tuple[str, Tensor, Tensor, Tensor, Tensor]]] = {
        "train": [],
        "internal_val": [],
        "heldout_test": [],
    }

    for split_name, work_id, author_year, url in CORPUS_SPECS:
        raw_path = raw_dir / f"{work_id}.txt"
        if not raw_path.is_file():
            print(f"Downloading {work_id} ({author_year}) ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "PolarLM-Research/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_bytes_file = resp.read()
            raw_path.write_bytes(raw_bytes_file)
        else:
            raw_bytes_file = raw_path.read_bytes()

        raw_sha = hashlib.sha256(raw_bytes_file).hexdigest()
        stripped = strip_gutenberg(raw_bytes_file.decode("utf-8", errors="strict"))
        body_bytes = stripped.encode("utf-8")
        body_sha = hashlib.sha256(body_bytes).hexdigest()

        manifest_works.append(
            {
                "split": split_name,
                "work_id": work_id,
                "author_year": author_year,
                "url": url,
                "raw_bytes": len(raw_bytes_file),
                "raw_sha256": raw_sha,
                "body_bytes": len(body_bytes),
                "body_sha256": body_sha,
            }
        )
        if split_name == "heldout_test" and not load_test:
            continue
        inp, tgt, vm, tm = encode_document_windows(body_bytes)
        if int(tm.sum().item()) != len(body_bytes) + 1:
            raise RuntimeError(f"target count mismatch on {work_id}")
        splits_data[split_name].append((work_id, inp, tgt, vm, tm))

    def pack(name: str) -> ByteLMSplit:
        items = splits_data[name]
        return ByteLMSplit(
            name=name,
            inputs=torch.cat([x[1] for x in items], dim=0),
            targets=torch.cat([x[2] for x in items], dim=0),
            valid_mask=torch.cat([x[3] for x in items], dim=0),
            target_mask=torch.cat([x[4] for x in items], dim=0),
            work_names=tuple(x[0] for x in items),
            work_window_counts=tuple(len(x[1]) for x in items),
        )

    train_split = pack("train")
    val_split = pack("internal_val")
    test_split = pack("heldout_test") if load_test else None

    counts = torch.zeros(VOCAB_SIZE, dtype=torch.float64)
    scored_train = train_split.targets[train_split.target_mask]
    counts.scatter_add_(0, scored_train, torch.ones_like(scored_train, dtype=torch.float64))
    counts[2:] += 1.0
    unigram_probs = counts / counts.sum()
    unigram_log_probs = torch.where(counts > 0, unigram_probs.log(), torch.full_like(unigram_probs, -1e9))

    manifest = {
        "version": VERSION,
        "vocab_size": VOCAB_SIZE,
        "window_len": WINDOW_LEN,
        "target_stride": TARGET_STRIDE,
        "works": manifest_works,
        "train_windows": len(train_split.inputs),
        "train_targets": int(train_split.target_mask.sum().item()),
        "val_windows": len(val_split.inputs),
        "val_targets": int(val_split.target_mask.sum().item()),
        "test_windows": len(test_split.inputs) if test_split is not None else None,
        "test_targets": int(test_split.target_mask.sum().item()) if test_split is not None else None,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    data = E1Data(
        train=train_split,
        internal_val=val_split,
        heldout_test=test_split,
        unigram_log_probs=unigram_log_probs,
        manifest=manifest,
    )
    torch.save(data, cache_path)
    return data
