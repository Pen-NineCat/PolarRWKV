"""Frozen L4 residual probes and crossed D threshold/codebook readouts, seed 0."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from .diag_graded import CORPUS_SPECS, DEFAULT_DATA_DIR, EOS_ID, encode_text_ids, strip_gutenberg, validation_windows
from .diag_spot_gap import book_indices, configure, inputs_info, load_model, paired_blocks
from .diag_spot_spacing import LF, SPACE
from PolarRWKV.v1.quantizer import stdnorm_last

TAPS = ["E"] + [f"L{i}.{sub}" for i in range(4) for sub in ("WKV", "FFN")]
HEADS = TAPS + [f"D.{th}.{code}" for th in ("T4", "K4") for code in ("linear", "power")]


def training_windows(seed: int, n=8192):
    """Sample full 64-byte training windows with 32 scored targets, skipping document edges."""
    manifest = json.loads((DEFAULT_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    hashes = {w["work_id"]: w["body_sha256"] for w in manifest["works"]}
    windows = []
    for split, work, _, _ in CORPUS_SPECS:
        if split != "train":
            continue
        path = DEFAULT_DATA_DIR / "raw" / f"{work}.txt"
        body = strip_gutenberg(path.read_text(encoding="utf-8", errors="replace"))
        if hashlib.sha256(body.encode()).hexdigest() != hashes[work]:
            raise ValueError(f"Corpus hash mismatch for {work}")
        ids = torch.tensor(encode_text_ids(body) + [EOS_ID])
        windows.append(ids.unfold(0, 65, 32))
    pool = torch.cat(windows)
    idx = torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))[:n]
    rows = pool[idx]
    return rows[:, :64].contiguous(), rows[:, 33:].contiguous()


def recode(z, theta):
    count = (z / theta).trunc().clamp(-4, 4)
    return count, count.sign() * torch.exp2(count.abs() - 1)


class Residuals:
    """Reconstruct pre-quantization residuals using the two residual additions per block."""

    def __init__(self, model, thresholds, stack):
        self.model, self.thresholds = model, thresholds
        self.parts = []
        self.verified = False
        layers = [model.embed_out]
        for block in model.blocks:
            layers.extend((block.wkv.out_proj, block.fc2))
        for layer in layers:
            stack.callback(layer.register_forward_hook(self.capture).remove)
        stack.callback(model.deep_quant.register_forward_hook(self.capture_d).remove)

    def capture(self, module, args, output):
        self.parts.append(output)

    def capture_d(self, module, args, output):
        self.pre, self.post = args[0], output[0]

    @torch.no_grad()
    def features(self, ids, valid, scored):
        self.parts.clear()
        self.model(ids, valid)
        x = self.parts[0]
        values = [stdnorm_last(x)[scored]]
        for update in self.parts[1:]:
            x = x + update
            values.append(stdnorm_last(x)[scored])
        pre_d = values[-1]
        for threshold in self.thresholds:
            values.extend(recode(pre_d, threshold))
        if not self.verified:
            torch.testing.assert_close(x[scored], self.pre[scored], atol=0, rtol=0)
            native = -1 if self.model.deep_quant.mode == "spot" else -4
            torch.testing.assert_close(values[native], self.post[scored], atol=0, rtol=0)
            self.verified = True
        self.parts.clear()
        return torch.stack(values)


def fit_heads(extractor, train, device, epochs=8):
    ids, targets = train
    n = targets.numel()
    rows = torch.empty(len(HEADS), n, 128, device=device)
    for i, batch in enumerate(ids.split(128)):
        batch = batch.to(device)
        valid = torch.ones_like(batch, dtype=torch.bool)
        scored = valid.clone()
        scored[:, :32] = False
        rows[:, 4096*i:4096*(i+1)] = extractor.features(batch, valid, scored)
    # One scalar per head, estimated on training features only. No per-channel adaptation.
    scale = torch.stack([x.square().mean().sqrt() for x in rows]).view(-1, 1, 1)
    rows.div_(scale)
    labels = targets.flatten().to(device)
    w = torch.nn.Parameter(torch.zeros(len(HEADS), 128, 259, device=device))
    b = torch.nn.Parameter(torch.zeros(len(HEADS), 1, 259, device=device))
    opt = torch.optim.Adam([w, b], lr=0.02)
    gen = torch.Generator().manual_seed(150)
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = 0.02 * (0.55 + 0.45 * math.cos(math.pi * epoch / (epochs - 1)))
        for idx in torch.randperm(n, generator=gen).to(device).split(2048):
            opt.zero_grad(set_to_none=True)
            logits = rows.index_select(1, idx).bmm(w) + b
            loss = F.cross_entropy(logits.flatten(0, 1), labels[idx].repeat(len(HEADS))) * len(HEADS)
            loss.backward()
            opt.step()
    return w.detach(), b.detach(), scale


@torch.no_grad()
def evaluate(extractor, data, heads, device):
    w, b, scale = heads
    chunks = []
    for start in range(0, len(data.inputs), 64):
        sl = slice(start, start + 64)
        valid = data.valid_mask[sl].to(device)
        scored = data.target_mask[sl].to(device)
        y = data.targets[sl].to(device)[scored]
        x = extractor.features(data.inputs[sl].to(device), valid, scored)
        logits = (x / scale).bmm(w) + b
        ce = F.cross_entropy(logits.flatten(0, 1), y.repeat(len(HEADS)), reduction="none")
        odds = logits[:, :, LF] - logits[:, :, SPACE]
        conditional = torch.where(y == LF, F.softplus(-odds), torch.where(y == SPACE, F.softplus(odds), 0.))
        chunks.append(torch.stack([logits.argmax(2) == y, ce.view(len(HEADS), -1), conditional], -1).cpu())
    return torch.cat(chunks, dim=1).numpy()


def run(device, seed):
    train = training_windows(seed)
    data = validation_windows()
    books = book_indices(data)
    models = {name: load_model(name, device) for name in ("T4", "K4")}
    thresholds = [m.deep_quant.theta.detach() for m in models.values()]
    report = {"sha256": inputs_info(), "sample_seed": seed, "n_train": train[1].numel(),
              "n_val": len(books), "theta": dict(zip(models, map(float, thresholds))), "heads": {}}
    results = {}
    for name, model in models.items():
        with ExitStack() as stack:
            ext = Residuals(model, thresholds, stack)
            heads = fit_heads(ext, train, device)
            results[name] = evaluate(ext, data, heads, device)
        report["heads"][name] = {
            key: {"accuracy": float(row[:, 0].mean(dtype=np.float64)),
                  "nll": float(row[:, 1].mean(dtype=np.float64)),
                  "conditional": float(row[:, 2].mean(dtype=np.float64))}
            for key, row in zip(HEADS, results[name])
        }
    report["contrasts"] = {}
    for key, a, b in (("pre_D", 8, 8), ("native_D", 9, 12),
                      ("fixed_linear", 9, 9), ("fixed_power", 12, 12)):
        delta = (results["K4"][b, :, :2] - results["T4"][a, :, :2]).astype(np.float64)
        delta[:, 0] *= 100
        report["contrasts"][key] = {
            "delta_pp_nll": delta.mean(0).tolist(), "ci95_pp_nll": paired_blocks(delta, books),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sample-seed", type=int, default=0)
    args = parser.parse_args()
    configure()
    print(json.dumps(run(args.device, args.sample_seed), indent=2, allow_nan=False))
