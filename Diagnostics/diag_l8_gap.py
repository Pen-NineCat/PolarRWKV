"""Localize the matched accuracy contrast without fitting models or altering predictions."""

import numpy as np
import torch

from Benchmarks.ByteLM import BYTE_OFFSET
from Benchmarks.IO import _atomic_write_json
from Experiments.train_long_pairs import ARMS, need, read, sha
from .diag_l8_replay import OUT, FROZEN, LENGTHS, SPACE, LF, file_id


KINDS = ["letter_inside", "letter_start", "space", "lf", "utf8", "digit", "other"]
SEEDS = range(3)


def kind(y, book):
    c = y - BYTE_OFFSET
    letter = ((c >= 65) & (c <= 90)) | ((c >= 97) & (c <= 122))
    after = np.r_[False, letter[:-1] & (book[:-1] == book[1:])]
    return np.select([letter & after, letter, c == 32, c == 10, c >= 128, (c >= 48) & (c <= 57)],
                     [0, 1, 2, 3, 4, 5], 6)


def load_rows(length, split, meta):
    rows = []
    for s in SEEDS:
        for a in ARMS:
            key = file_id(length, split, s, a)
            path = OUT / (key + ".npz")
            info = meta["runs"][key]
            need(sha(path) == info["sha256"], "Changed cache: " + key)
            with np.load(path) as z:
                r = dict(z)
            y, book = r.pop("y"), r.pop("book")
            if not rows:
                target, labels = y, book
            need(len(y) == info["n"] and np.array_equal(target, y) and np.array_equal(labels, book), key)
            rows.append(r)
    return target, labels, rows[::2], rows[1::2]


def summarize(d, idx):
    """Each column is a seed pair. Contributions sum to the full micro-averaged gap."""
    part = d[idx]
    n = len(part)
    hits = part.sum(axis=0)
    return dict(n=n, net=hits.tolist(), pp=100 * float(part.mean()) if n else None,
                pp_by_seed=(100 * hits / n).tolist() if n else None,
                contribution=100 * float(hits.mean()) / len(d),
                gain=int((part > 0).sum()), loss=int((part < 0).sum()))


def controls(y, book, length):
    pos = np.arange(len(y))
    first = np.flatnonzero(np.r_[True, book[1:] != book[:-1]])
    starts = first[book]
    prev = np.where(pos == starts, -1, np.roll(y, 1)).astype(np.int64)
    last_lf = np.maximum.accumulate(np.where(prev == LF, pos, -1))
    age = np.where(last_lf >= starts, pos - last_lf, -1)
    types = kind(y, book)
    return {"kind": types, "byte": y, "bigram": (prev + 1) * 259 + y,
            "context": (types * 6 + np.searchsorted([0, 32, 55, 65, 75], age, side="right")),
            "position": ((pos - starts) % length) // (length // 4)}


def composition(g, d, size):
    count = np.bincount(g, minlength=size)
    hits = np.bincount(g, weights=d.mean(1), minlength=size)
    return count / len(d), np.divide(hits * 100, count, out=np.zeros_like(hits), where=count > 0)


def decompose(a, b):
    """Symmetric composition vs within-group contrast on common support, residual elsewhere."""
    w0, d0 = a
    w1, d1 = b
    common = (w0 > 0) & (w1 > 0)
    mix = (w1 - w0) * (d0 + d1) / 2
    within = (d1 - d0) * (w0 + w1) / 2
    delta = w1 * d1 - w0 * d0
    return dict(mix_pp=float(mix[common].sum()), within_pp=float(within[common].sum()),
                exclusive_pp=float(delta[~common].sum()), gap_pp=float(delta.sum()),
                shared_val_mass=float(w0[common].sum()), shared_test_mass=float(w1[common].sum()))


def bootstrap(d, book, seed):
    """Resample 4096-target blocks within each book, sharing draws across all six models."""
    rng = np.random.default_rng(seed)
    sums = np.zeros(4000)
    den = np.zeros(4000)
    for b in np.unique(book):
        v = d[book == b].mean(1)
        starts = np.arange(0, len(v), 4096)
        sizes = np.diff(np.r_[starts, len(v)])
        totals = np.add.reduceat(v, starts)
        idx = rng.integers(len(starts), size=(len(sums), len(starts)))
        sums += totals[idx].sum(1)
        den += sizes[idx].sum(1)
    return 100 * sums / den


def per_split(length, split, meta):
    y, book, t4, k4 = load_rows(length, split, meta)
    groups = controls(y, book, length)
    def diff(func):
        return np.column_stack([np.asarray(func(b), dtype=np.float64) - func(a) for a, b in zip(t4, k4)])

    d = diff(lambda row: row["rank"] == 1).astype(np.int8)
    nll = diff(lambda row: row["nll"])
    merged = diff(lambda row: row["merged"])
    cond = diff(lambda row: row["conditional"])
    names = meta["protocol"]["books"][split]
    res = summarize(d, slice(None))
    res.update(nll=float(nll.mean()), nll_by_seed=nll.mean(0).tolist(),
               merged_pp=float(100 * merged.mean()), separator_nll=float(cond.mean()),
               rest_nll=float((nll - cond).mean()), topk={}, winner={}, by_book={}, by_kind={})
    for i, name in enumerate(names):
        mask = book == i
        cuts = summarize(d, mask)
        cuts.update(nll=float(nll[mask].mean()), without_pp=float(100 * d[~mask].mean()),
                    by_kind=[int(d[mask & (groups["kind"] == j)].sum()) for j in range(len(KINDS))])
        res["by_book"][name] = cuts
    for j, key in enumerate(KINDS):
        part = groups["kind"] == j
        cuts = summarize(d, part)
        if part.any():
            cuts["nll_contribution"] = float(nll[part].sum() / nll.size)
        res["by_kind"][key] = cuts
    for k in (2, 3, 5, 10):
        dk = diff(lambda row: row["rank"] <= k)
        res["topk"][str(k)] = summarize(dk, slice(None))
    # If one model is correct, the other model's rank quantifies the severity of the disagreement.
    wrong_rank = np.column_stack([np.maximum(a["rank"], b["rank"]) for a, b in zip(t4, k4)])
    for name, mask in (("rank2", wrong_rank == 2), ("rank3_5", (wrong_rank > 2) & (wrong_rank <= 5)),
                       ("rank6plus", wrong_rank >= 6)):
        res["winner"][name] = summarize(np.where(mask, d, 0), slice(None))
    if split == "val" and length == 256:
        use = np.zeros(len(y) // 256, dtype=bool)
        use[torch.linspace(0, len(use)-1, 1024, dtype=torch.long).numpy()] = True
        use = np.repeat(use, 256)
        res["selection"] = summarize(d, use)
        res["outside_selection"] = summarize(d, ~use)
    for n, mask in [("consistent", np.abs(d.sum(1)) == 3), ("at_least_two", np.abs(d.sum(1)) >= 2)]:
        res[n] = summarize(d, mask)
    code_sizes = {"kind": len(KINDS), "byte": 259, "bigram": 260 * 259, "position": 4, "context": 42}
    weights = {k: composition(x, d, code_sizes[k]) for k, x in groups.items()}
    res["position_pp"] = weights["position"][1].tolist()
    ci = bootstrap(d, book, 20261216 + int(split == "test"))
    res["block95"] = np.quantile(ci, [.025, .975]).tolist()
    return res, weights, ci


def main():
    meta = read(OUT / "replay.json")
    need(meta["protocol"]["archive"] == FROZEN, "Wrong archive")
    report = {}
    for length in LENGTHS:
        if not all(file_id(length, p, s, a) in meta["runs"] for p in ("val", "test") for s in SEEDS for a in ARMS):
            continue
        val, left, ci0 = per_split(length, "val", meta)
        test, right, ci1 = per_split(length, "test", meta)
        comp = {k: decompose(left[k], right[k]) for k in left}
        report[str(length)] = dict(val=val, test=test, composition=comp,
                                   contrast_block95=np.quantile(ci1 - ci0, [.025, .975]).tolist())
        print(length, val["pp"], test["pp"], comp["kind"], flush=True)
        _atomic_write_json(OUT / "contrast.json", report)


if __name__ == "__main__":
    main()
