"""Post-hoc word identity and position checks. Word removals change scoring masks only."""

import re

import numpy as np

from Benchmarks.ByteLM import BYTE_OFFSET
from Benchmarks.IO import _atomic_write_json
from Experiments.train_lm_long import load_gutenberg_streams
from Experiments.train_long_pairs import ARMS, need, read
from .diag_l8_gap import OUT, SEEDS, composition, decompose, kind, load_rows, summarize
from .diag_l8_letters import WORD, training_words
from .diag_l8_replay import LENGTHS, SPLITS, file_id, SPACE


def index_words(docs, size, index):
    parts, offsets = [], []
    for _, tokens in docs:
        raw = (tokens[1:-1].numpy() - BYTE_OFFSET).astype("uint8").tobytes()
        n = (len(raw) + 1) // size * size if size != 64 else len(raw) + 1
        ids = np.zeros(n, dtype=np.int32)
        pos = np.zeros(n, dtype=np.int32)
        for m in WORD.finditer(raw):
            if m.start() >= n:
                break
            word = m[0].lower()
            ids[m.start():m.end()] = index.setdefault(word, len(index) + 1)
            pos[m.start():m.end()] = np.arange(1, 1 + min(m.end(), n) - m.start())
        parts.append(ids)
        offsets.append(pos)
    return np.concatenate(parts), np.concatenate(offsets)


def predict_stats(rows, mask, y):
    result = []
    for r in rows:
        p = r["pred"][mask]
        rank = r["rank"][mask]
        result.append(dict(hits=int((p == y[mask]).sum()), space=int((p == SPACE).sum()),
                           rank2=int((rank == 2).sum()), top5=int((rank <= 5).sum()),
                           nll=float(r["nll"][mask].mean()), mean_margin=float(r["margin"][mask].mean())))
    return result


def by_word(length, split, meta, idx, ids, pos, train, common):
    y, book, t4, k4 = load_rows(length, split, meta)
    inside = pos >= 2
    need(np.array_equal(inside, kind(y, book) == 0), "Incorrect tokenization")
    d = np.column_stack([(k["rank"] == 1).astype(np.int8) - (t["rank"] == 1) for t, k in zip(t4, k4)])
    counts = np.bincount(ids[inside], minlength=len(idx)+1)
    hits = np.stack([np.bincount(ids[inside], weights=v[inside], minlength=len(idx)+1)
                     for v in d.T], axis=1).astype(int)
    words = [b""] + list(idx)
    ordered = np.argsort(hits.sum(1))
    def ranked(order):
        return [dict(word=words[i].decode(), n=int(counts[i]), train=train[words[i]], net=hits[i].tolist())
                for i in order[:15]]
    res = dict(low=ranked(ordered), high=ranked(ordered[::-1]),
               common=summarize(d, inside & common[ids]), exclusive=summarize(d, inside & ~common[ids]))
    for limit in (0, 9, 99):
        rare = np.array([train[w] <= limit for w in words])
        res[f"train_le_{limit}"] = summarize(d, inside & rare[ids])
    # Compare groups with identical lower-case word types. First letters are excluded.
    res["only_common"] = summarize(d, ~inside | common[ids])
    if split == "test":
        target = (ids == idx[b"martian"]) | (ids == idx[b"martians"])
        res["martian"] = summarize(d, target & inside)
        res["without_martian"] = summarize(d, ~(target & inside))
        res["without_word"] = summarize(d, ~target)
        res["word_by_pos"] = {str(i): summarize(d, target & (pos == i)) for i in range(1, 9)}
        res["last_n"] = {}
        # Lower-case n after 'Martia', excluding all-capital headings and context boundaries.
        bpos = np.flatnonzero(np.r_[True, book[1:] != book[:-1]])[book]
        raw = (y - BYTE_OFFSET).astype("uint8").tobytes()
        selected = np.zeros(len(y), dtype=bool)
        selected[[m.start()+6 for m in re.finditer(rb"Martian", raw)]] = True
        full = np.ones_like(selected) if length == 64 else (np.arange(len(y)) - bpos) % length >= 5
        mask = target & selected & full & (pos == 7)
        for a, rows in zip(ARMS, (t4, k4)):
            res["last_n"][a] = predict_stats(rows, mask, y)
        res["last_n"]["eligible"] = int(mask.sum())
    return res, composition(np.where(inside, ids, 0), np.where(inside[:, None], d, 0), len(idx)+1)


def main():
    meta = read(OUT / "replay.json")
    streams = load_gutenberg_streams()
    train = training_words(streams["train"])
    result = {"train_marti": {k.decode(): n for k, n in train.items() if k.startswith(b"marti")}}
    for length in LENGTHS:
        if not all(file_id(length, p, s, a) in meta["runs"] for p in SPLITS for s in SEEDS for a in ARMS):
            continue
        index = {}
        vv = index_words(streams["internal_val"], length, index)
        tt = index_words(streams["heldout_test"], length, index)
        common = np.logical_and(*[np.bincount(ids[pos >= 2], minlength=len(index)+1) > 0
                                  for ids, pos in (vv, tt)])
        val, a = by_word(length, "val", meta, index, *vv, train, common)
        test, b = by_word(length, "test", meta, index, *tt, train, common)
        result[length] = dict(val=val, test=test, comp=decompose(a, b), common_types=int(common.sum()))
        print(length, test["martian"], test["without_martian"]["pp"], flush=True)
        _atomic_write_json(OUT / "words.json", result)


if __name__ == "__main__":
    main()
