"""Matched layout intervention at fixed byte offsets, using frozen L8 checkpoints."""

import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from Benchmarks.IO import _atomic_write_json
from Experiments.budget import build_lm
from Experiments.train_long_pairs import ARMS, NAME, need, protocol, read, sha
from Experiments.train_lm_long import build_non_overlapping_blocks, load_gutenberg_streams
from .diag_l8_replay import ARCHIVE, FROZEN, OUT, SPACE, LF, SPLITS, file_id


def reflow(tokens, width):
    """Keep paragraph breaks and repeated whitespace intact. Only replace isolated SP/LF."""
    raw = tokens.numpy()
    out = raw.copy()
    white = (raw == LF) | (raw == SPACE)
    soft = white & ~np.roll(white, 1) & ~np.roll(white, -1)
    out[soft] = SPACE
    # Width counts printable bytes. Hard breaks restart the column counter.
    start, last = 1, -1
    for idx in np.flatnonzero(soft | (raw == LF)):
        if idx - start > width and last >= start:
            out[last] = LF
            start = last + 1
        if soft[idx]:
            last = idx
        else:
            start, last = idx + 1, -1
    if len(raw) - 1 - start > width and last >= start:
        out[last] = LF
    need(np.all((raw == out) | soft), "Edited non-separator")
    return torch.from_numpy(out)


@torch.no_grad()
def predict(model, docs, details):
    x, y = build_non_overlapping_blocks(docs, 256)
    preds = []
    for start in range(0, len(x), 32):
        ids = x[start:start+32].cuda()
        logits = model(ids, torch.ones_like(ids, dtype=torch.bool),
                       details=details and start < 128, all_valid=True)[0]
        preds.append(logits.argmax(-1).cpu())
    return torch.cat(preds).numpy().reshape(-1).astype("int16"), y.numpy().reshape(-1)


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    need(sha(ARCHIVE) == FROZEN, "Wrong archive")
    prefix = "Results/" + NAME + "/"
    plan = protocol()
    streams = load_gutenberg_streams()
    meta = read(OUT / "replay.json")
    need(meta["protocol"]["archive"] == FROZEN, "Wrong original replay")
    path = OUT / "reflow.json"
    audit = read(path) if path.exists() else dict(source=sha(Path(__file__)), archive=FROZEN, results={})
    need(audit["source"] == sha(Path(__file__)), "Reflow source differs")
    with ZipFile(ARCHIVE) as z:
        need(json.loads(z.read(prefix + "paired_protocol.json")) == plan, "Training environment changed")
        for width in (65, 72):
            for key, split in SPLITS.items():
                docs = [(b, reflow(stream, width)) for b, stream in streams[split]]
                for s in range(3):
                    uid = f"{width}_{key}_{s}"
                    if uid in audit["results"]:
                        continue
                    preds, base = [], []
                    for a in ARMS:
                        name, = [n for n in z.namelist() if n.startswith(prefix + f"seed{s}/{a}/") and n.endswith(".pt")]
                        state = torch.load(io.BytesIO(z.read(name)), weights_only=True, map_location="cpu")
                        cfg = plan["configs"][a]
                        need(state["config"] == cfg and state["seed"] == s, "Wrong weights")
                        model = build_lm(cfg, seed=s, n_layers=8, width=256, heads=4, ff_width=512)
                        model.load_state_dict(state["best_model"], strict=True)
                        pred, y = predict(model.cuda().eval(), docs, key == "val")
                        del model
                        preds.append(pred)
                        tag = file_id(256, key, s, a)
                        cache = OUT / (tag + ".npz")
                        need(sha(cache) == meta["runs"][tag]["sha256"], "Wrong original data")
                        with np.load(cache) as old:
                            original, books = old["y"], old["book"]
                            base.append(old["pred"])
                    sep = (y == LF) | (y == SPACE)
                    need(np.array_equal(sep, (original == LF) | (original == SPACE)), "Changed target groups")
                    def score(mask):
                        diff = (preds[1] == y).astype(int) - (preds[0] == y)
                        baseline = (base[1] == original).astype(int) - (base[0] == original)
                        return dict(n=int(mask.sum()), changed=int(((y != original) & mask).sum()),
                                    hits=[int(((p == y) & mask).sum()) for p in preds],
                                    delta=int(diff[mask].sum()), sep=int(diff[mask & sep].sum()),
                                    original=int(baseline[mask].sum()), orig_sep=int(baseline[mask & sep].sum()))
                    row = dict(target_sha256=hashlib.sha256(y.tobytes()).hexdigest(), total=score(books >= 0),
                               books={name: score(books == i) for i, (name, _) in enumerate(docs)})
                    audit["results"][uid] = row
                    _atomic_write_json(path, audit)
                    print(uid, row["total"], flush=True)


if __name__ == "__main__":
    main()
