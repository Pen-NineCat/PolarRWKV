"""Frozen L8 byte-level replay. Preserve each original batching, masking and state path."""

import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from Benchmarks.ByteLM import BYTE_OFFSET, ByteLMSplit, E1Data, prepare_corpus
from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import E1_DIR, RESULTS_DIR
from Experiments.budget import build_lm
from Experiments.train_lm_long import build_non_overlapping_blocks, load_gutenberg_streams
from Experiments.train_long_pairs import ARMS, LOCAL, NAME, need, protocol, read, sha

ARCHIVE = RESULTS_DIR / "archives" / (NAME + ".zip")
FROZEN = "d44149afb48522d5e000fc3eaecb3eac3d16fa6b6bacbe7e25dc697b18454da7"
OUT = LOCAL / "rwkv7-long-paired-l8-gap-s012-v1"
SPACE, LF = BYTE_OFFSET + 32, BYTE_OFFSET + 10
SPLITS = {"val": "internal_val", "test": "heldout_test"}
LENGTHS = {256: "ctx", 64: "e1_64", 4096: "stream_4096"}


def features(logits, y):
    """Original argmax, rank (first index breaks ties), signed margin and separator diagnostic."""
    z = logits.reshape(-1, logits.shape[-1])
    y = y.reshape(-1)
    pred = z.argmax(1)
    best = z.gather(1, y[:, None])
    rank = 1 + ((z > best) | ((z == best) & (torch.arange(z.shape[1], device=z.device) < y[:, None]))).sum(1)
    nll = F.cross_entropy(z, y, reduction="none")
    sp, lf = z[:, SPACE].clone(), z[:, LF].clone()
    other = z.clone()
    other.scatter_(1, y[:, None], -torch.inf)
    margin = best[:, 0] - other.amax(1)
    merged = z.clone()
    merged[:, SPACE] = torch.logaddexp(sp, lf)
    merged[:, LF] = -torch.inf
    ok = merged.argmax(1) == torch.where(y == LF, SPACE, y)
    cond = torch.where(y == LF, F.softplus(sp - lf),
                       torch.where(y == SPACE, F.softplus(lf - sp), 0.))
    return torch.stack([pred, rank, nll, margin, ok, cond, lf - sp], 1).reshape(*logits.shape[:-1], 7)


def batches(length, docs, split):
    if length == 64:
        for i in range(0, len(split.inputs), 64):
            idx = slice(i, i + 64)
            yield i, split.inputs[idx], split.targets[idx], split.valid_mask[idx], split.target_mask[idx]
    else:
        inputs, targets = build_non_overlapping_blocks(docs, length)
        for i in range(0, len(inputs), 32):
            x = inputs[i:i+32]
            yield i, x, targets[i:i+32], torch.ones_like(x, dtype=torch.bool), None


def labels(length, docs):
    sizes = [(len(stream) - 1) // length * length if length != 64 else len(stream) - 1
             for _, stream in docs]
    y = np.concatenate([stream[1:n+1].numpy() for (_, stream), n in zip(docs, sizes)])
    return y, np.repeat(np.arange(len(docs)), sizes)


@torch.no_grad()
def replay(model, length, docs, split, is_val, device):
    result = []
    for start, inputs, targets, valid, mask in batches(length, docs, split):
        state = None
        pieces = []
        for x, y, vm in zip(inputs.split(256, dim=1), targets.split(256, dim=1), valid.split(256, dim=1)):
            x, y, vm = x.to(device), y.to(device), vm.to(device)
            if length == 4096:
                logits, _, state = model(x, vm, state=state, return_state=True, all_valid=True)
            elif length == 256:
                logits = model(x, vm, details=is_val and start < 128, all_valid=True)[0]
            else:
                logits = model(x, vm)[0]
            pieces.append(features(logits, y))
        row = torch.cat(pieces, 1).reshape(-1, 7).cpu()
        result.append(row if mask is None else row[mask.reshape(-1)])
    rows = torch.cat(result).numpy()
    y, book = labels(length, docs)
    if length == 64:
        need(np.array_equal(y, split.targets[split.target_mask].numpy()), "E1 byte order changed")
    need(len(y) == len(rows) and np.all((rows[:, 0] == y) == (rows[:, 1] == 1)), "Prediction alignment error")
    return dict(y=y.astype("int16"), book=book.astype("int8"), pred=rows[:, 0].astype("int16"),
                rank=rows[:, 1].astype("int16"), nll=rows[:, 2], margin=rows[:, 3],
                merged=rows[:, 4].astype(bool), conditional=rows[:, 5], lf_logit=rows[:, 6])


def file_id(length, split, seed, arm):
    return f"{length}_{split}_{seed}_{arm}"


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    need(sha(ARCHIVE) == FROZEN, "Archive hash mismatch")
    plan = protocol()
    prefix = "Results/" + NAME + "/"
    with ZipFile(ARCHIVE) as z:
        need(plan == json.loads(z.read(prefix + "paired_protocol.json")), "Environment differs")
        pairs = json.loads(z.read(prefix + "analysis/paired.json"))
    streams = load_gutenberg_streams()
    corpus = prepare_corpus(E1_DIR, load_test=True)
    meta = dict(archive=FROZEN, source=sha(Path(__file__)), books={k: [b for b, _ in streams[v]]
                for k, v in SPLITS.items()}, primary=256, controls=[64, 4096], torch=str(torch.__version__))
    OUT.mkdir(parents=True, exist_ok=True)
    status = OUT / "replay.json"
    info = read(status) if status.exists() else {"protocol": meta, "runs": {}}
    need(info["protocol"] == meta, "Changed diagnostic code or protocol")
    with ZipFile(ARCHIVE) as z:
        for length in LENGTHS:
            for seed in range(3):
                for arm in ARMS:
                    cfg = plan["configs"][arm]
                    stem = prefix + f"seed{seed}/{arm}/"
                    path, = [k for k in z.namelist() if k.startswith(stem) and k.endswith(".pt")]
                    raw = z.read(path)
                    need(hashlib.sha256(raw).hexdigest() == pairs["hashes"][str(seed)][arm]["checkpoint"],
                         "Changed checkpoint")
                    state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
                    need(state["config"] == cfg and state["seed"] == seed and state["best_step"] == 5000,
                         "Wrong model metadata")
                    model = build_lm(cfg, seed=seed, n_layers=8, width=256, heads=4, ff_width=512)
                    model.load_state_dict(state["best_model"], strict=True)
                    model.cuda().eval()
                    for key, split in SPLITS.items():
                        tag = file_id(length, key, seed, arm)
                        final = OUT / (tag + ".npz")
                        if tag in info["runs"]:
                            need(info["runs"][tag]["sha256"] == sha(final), "Changed byte cache")
                            continue
                        data = replay(model, length, streams[split], getattr(corpus, split), key == "val", "cuda")
                        row = pairs["rows"][str(seed)][arm]
                        field = key + "_" + LENGTHS[length]
                        delta = int((data["rank"] == 1).sum()) - round(len(data["y"]) * row[field + "_acc_pct"] / 100)
                        nll = float(data["nll"].mean(dtype=np.float64)) - row[field + "_nll"]
                        np.savez(final, **data)
                        info["runs"][tag] = dict(n=len(data["y"]), delta_hits=delta,
                                                 delta_nll=nll, sha256=sha(final))
                        _atomic_write_json(status, info)
                        print(tag, len(data["y"]), f"archive delta hits={delta}, NLL={nll:.3g}", flush=True)
                    del model


if __name__ == "__main__":
    main()
