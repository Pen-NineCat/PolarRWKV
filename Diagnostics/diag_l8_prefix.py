"""Cross two observed prefixes with identical prior histories. Exploratory, no fitting."""

import io
import json
import os
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from Benchmarks.IO import _atomic_write_json
from Experiments.budget import build_lm
from Experiments.train_lm_long import load_gutenberg_streams
from Experiments.train_long_pairs import ARMS, NAME, need, protocol, sha
from PolarRWKV.v1.quantizer import stdnorm_last
from .diag_l8_replay import ARCHIVE, BYTE_OFFSET, FROZEN, OUT, SPACE


def histories(streams):
    """Keep the 64 bytes immediately before each name, including original delimiters."""
    result = {}
    for word in ("Martian", "Dorian"):
        found = []
        for _, ids in streams["heldout_test"]:
            raw = (ids[1:-1].numpy() - BYTE_OFFSET).astype("uint8").tobytes()
            # Includes Martians. Exclude headings and the middle of a letter run.
            for match in re.finditer(rb"(?<![A-Za-z])" + word.encode(), raw):
                i = match.start()
                if i >= 64:
                    found.append(ids[1+i-64:1+i])
        result[word] = torch.stack(found)
    # Unrelated comparison histories from each training book, sampled without inspecting scores.
    gen = torch.Generator().manual_seed(20261216)
    found = []
    for _, ids in streams["train"]:
        indices = torch.where(ids == SPACE)[0]
        indices = indices[indices >= 64]
        sample = indices[torch.randperm(len(indices), generator=gen)[:32]]
        found.extend(ids[i-63:i+1] for i in sample)
    result["train"] = torch.stack(found)
    return result


def scores(z):
    n = BYTE_OFFSET + ord("n")
    pred = z.argmax(1)
    return dict(n=len(pred), hits=int((pred == n).sum()), space=int((pred == SPACE).sum()),
                n_minus_space=float((z[:, n] - z[:, SPACE]).mean()),
                nll=float(-z.log_softmax(1)[:, n].mean()))


@torch.no_grad()
def crossed(model, history, prefix):
    tail = torch.tensor([BYTE_OFFSET + b for b in prefix.encode()]).expand(len(history), -1)
    inputs = torch.cat((history, tail), dim=1)
    captured = []
    def hook(module, args, out):
        captured.append((args[0][:, -1], out[0][:, -1]))
    handle = model.deep_quant.register_forward_hook(hook)
    original, continuous = [], []
    try:
        for batch in inputs.split(32):
            x = batch.cuda()
            logits = model(x, torch.ones_like(x, dtype=torch.bool), all_valid=True)[0]
            original.append(logits[:, -1])
            before, codes = captured.pop()
            # Readout sensitivity only. Keep the head and each token's code-vector norm fixed.
            u = stdnorm_last(before)
            matched = u * (codes.norm(dim=-1, keepdim=True) / u.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            continuous.append(model.lm_head(matched))
    finally:
        handle.remove()
    return dict(native=scores(torch.cat(original)), continuous_D=scores(torch.cat(continuous)))


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    need(sha(ARCHIVE) == FROZEN, "Wrong archive")
    prefix = "Results/" + NAME + "/"
    plan = protocol()
    contexts = histories(load_gutenberg_streams())
    result = dict(archive=FROZEN, source=sha(Path(__file__)), pairs={})
    with ZipFile(ARCHIVE) as z:
        need(json.loads(z.read(prefix + "paired_protocol.json")) == plan, "Changed protocol")
        for seed in range(3):
            result["pairs"][seed] = {}
            for arm in ARMS:
                path, = [n for n in z.namelist() if n.startswith(prefix + f"seed{seed}/{arm}/") and n.endswith(".pt")]
                state = torch.load(io.BytesIO(z.read(path)), map_location="cpu", weights_only=True)
                cfg = plan["configs"][arm]
                need(cfg == state["config"] and seed == state["seed"], "Wrong model")
                model = build_lm(cfg, seed=seed, n_layers=8, width=256, heads=4, ff_width=512)
                model.load_state_dict(state["best_model"], strict=True)
                model.cuda().eval()
                result["pairs"][seed][arm] = {key: {word: crossed(model, data, word)
                                                    for word in ("Martia", "Doria")} for key, data in contexts.items()}
                print(seed, arm, "complete", flush=True)
                del model
    _atomic_write_json(OUT / "crossed.json", result)


if __name__ == "__main__":
    main()
