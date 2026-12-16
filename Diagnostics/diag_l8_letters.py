"""Describe ASCII word continuation errors using only the 11 training books as the lexicon."""

import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from Benchmarks.ByteLM import BYTE_OFFSET
from Benchmarks.IO import _atomic_write_json
from Experiments.train_lm_long import load_gutenberg_streams
from Experiments.train_long_pairs import ARMS, need, read, sha
from .diag_l8_gap import OUT, SEEDS, composition, decompose, file_id, kind, summarize
from .diag_l8_replay import SPLITS, LENGTHS


WORD = re.compile(rb"[A-Za-z]+")


def training_words(docs):
    return Counter(m[0].lower() for _, tokens in docs
                   for m in WORD.finditer((tokens[1:-1].numpy() - BYTE_OFFSET).astype("uint8").tobytes()))


def word_features(counts):
    # Count next letters by within-word prefix. A final space stands for any word boundary.
    prefix = defaultdict(Counter)
    for word, count in counts.items():
        for i in range(1, len(word) + 1):
            prefix[word[:i]][word[i:i+1] or b" "] += count

    @lru_cache(maxsize=None)
    def encode(word):
        word = word.lower()
        rows = []
        for i in range(1, len(word)):
            options = prefix.get(word[:i], {})
            top = max(options.values(), default=0)
            actual = options.get(word[i:i+1], 0)
            # 0 unseen prefix, 1 continuation never observed, 2 minority, 3 modal
            # with <50% share, 4 modal with >=50% share.
            mode = (0 if not top else 1 if not actual else 2 if actual < top else
                    3 if 2 * actual < sum(options.values()) else 4)
            rows.append((min(i, 5), mode, min(len(word), 9), counts[word]))
        return np.array(rows, dtype=np.int32)
    return encode


def annotate(tokens, encode):
    raw = (tokens[1:-1].numpy() - BYTE_OFFSET).astype("uint8").tobytes()
    v = np.zeros((len(raw) + 1, 6), dtype=np.int32)
    seen = Counter()
    for m in WORD.finditer(raw):
        word = m[0]
        if len(word) >= 2:
            rows = v[m.start()+1:m.end()]
            rows[:, :4] = encode(word)
            rows[:, 4] = int(65 <= word[0] <= 90)
            rows[:, 5] = int(seen[word.lower()] > 0)
        seen[word.lower()] += 1
    return v


def compare(length, split, features, meta):
    rows = []
    for s in SEEDS:
        for arm in ARMS:
            tag = file_id(length, split, s, arm)
            path = OUT / (tag + ".npz")
            need(meta["runs"][tag]["sha256"] == sha(path), "Cache mismatch")
            with np.load(path) as z:
                rows.append({k: z[k] for k in ("y", "book", "pred", "rank", "nll", "margin")})
    book, y = rows[0]["book"], rows[0]["y"]
    v = np.concatenate([f[:(book == i).sum()] for i, f in enumerate(features)])
    inside = v[:, 0] > 0
    need(np.array_equal(inside, kind(y, book) == 0), "Word mask differs")
    a, b = rows[::2], rows[1::2]
    def diff(fn):
        return np.column_stack([fn(k).astype(float) - fn(t) for t, k in zip(a, b)])
    d = diff(lambda row: row["rank"] == 1).astype(np.int8)
    nll = diff(lambda r: r["nll"])
    groups = dict(offset=v[:, 0], mode=v[:, 1], length=v[:, 2],
                  frequency=np.searchsorted([1, 10, 100, 1000, 10000], v[:, 3], side="right"),
                  capital=v[:, 4], repeated=v[:, 5], book=book)
    res = summarize(d, inside)
    res["nll_ppm"] = 1e6 * float(nll[inside].sum() / nll.size)
    res["topk_pp"] = {str(k): float(100 * diff(lambda r: r["rank"] <= k)[inside].mean()) for k in (2, 3, 5)}
    for key, field in groups.items():
        res[key] = {}
        for j in np.unique(field[inside]):
            idx = inside & (field == j)
            row = summarize(d, idx)
            row["nll_ppm"] = 1e6 * float(nll[idx].sum() / nll.size)
            res[key][str(j)] = row
    # The competitor at a flip may be a letter or an early word boundary.
    def letters(r):
        p = r["pred"] - BYTE_OFFSET
        return ((p >= 65) & (p <= 90)) | ((p >= 97) & (p <= 122))
    both_letters = np.column_stack([letters(k) & letters(t) for t, k in zip(a, b)])
    res["letter_vs_letter"] = summarize(np.where(both_letters, d, 0), inside)
    res["boundary_vs_letter"] = summarize(np.where(~both_letters, d, 0), inside)
    margin = np.column_stack([np.minimum(k["margin"], t["margin"]) for t, k in zip(a, b)])
    res["near_miss"] = {str(t): summarize(np.where(margin >= -t, d, 0), inside) for t in (0.1, 0.5, 1.)}
    group = (groups["offset"] * 5 + groups["mode"]) * 6 + groups["frequency"]
    groups_all = np.where(inside, 1 + group, 0)
    return res, composition(groups_all, np.where(inside[:, None], d, 0), 181)


def main():
    meta = read(OUT / "replay.json")
    docs = load_gutenberg_streams()
    encode = word_features(training_words(docs["train"]))
    features = {key: [annotate(tokens, encode) for _, tokens in docs[sp]] for key, sp in SPLITS.items()}
    result = {}
    for length in LENGTHS:
        if not all(file_id(length, p, s, a) in meta["runs"] for p in SPLITS for s in SEEDS for a in ARMS):
            continue
        val, l = compare(length, "val", features["val"], meta)
        test, r = compare(length, "test", features["test"], meta)
        result[length] = dict(val=val, test=test, composition=decompose(l, r))
        print(length, "letter contribution pp", val["contribution"], test["contribution"], flush=True)
        _atomic_write_json(OUT / "letters.json", result)


if __name__ == "__main__":
    main()
