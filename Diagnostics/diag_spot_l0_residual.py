"""Intervene on the final FFN residual with frozen native D and LM head."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch

from .diag_graded import validation_windows
from .diag_spot_gap import CHECKPOINTS, book_indices, categories, configure, load_model
from .diag_spot_l0 import paired, sha256
from .diag_spot_probes import Residuals
from .diag_spot_spacing import metrics, spacing_rows
from Experiments.train_spot_l0 import load_checkpoint

SCALES = (0., 0.5, 0.9, 1., 1.1)


@torch.no_grad()
def score_scales(model, data, device):
    chunks = {s: [] for s in SCALES}
    with ExitStack() as stack:
        tap = Residuals(model, [], stack)
        for start in range(0, len(data.inputs), 64):
            sl = slice(start, start + 64)
            ids, valid, scored, targets = [t[sl].to(device) for t in
                                           (data.inputs, data.valid_mask, data.target_mask, data.targets)]
            tap.parts.clear()
            native = model(ids, valid)[0]
            x = tap.parts[0]
            for update in tap.parts[1:-1]:
                x = x + update
            last = tap.parts[-1]
            for scale in SCALES:
                z = x + scale * last
                codes = model.deep_quant(z, valid)[0]
                logits = model.lm_head(codes)
                if scale == 1.:
                    torch.testing.assert_close(logits[scored], native[scored], rtol=0, atol=0)
                chunks[scale].append(spacing_rows(logits[scored], targets[scored]))
    return {s: torch.cat(v).double().cpu().numpy() for s, v in chunks.items()}


def run(run_dir, device):
    data = validation_windows()
    books, kind = book_indices(data), categories(data)[0]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    models = {k: load_model(k, device) for k in ("T4", "K4")}
    digests = {k: sha256(CHECKPOINTS[k]) for k in models}
    for r in summary["results"]:
        path = run_dir / r["checkpoint"]
        if sha256(path) != r["sha256"]:
            raise ValueError(f"Checkpoint mismatch: {path}")
        digests[r["site"]] = r["sha256"]
        models[r["site"]] = load_checkpoint(path, device)
    if set(models) != {"T4", "K4", "f1", "f2"} or summary["protocol"]["steps"] != 5000:
        raise ValueError("Expected both full runs")
    report = {"sha256": digests, "models": {}, "vs_K4": {}}
    for name, model in models.items():
        scores = score_scales(model, data, device)
        report["models"][name] = {s: metrics(v) for s, v in scores.items()}
        if name == "K4":
            ref = scores
        elif name in ("f1", "f2"):
            report["vs_K4"][name] = {s: paired(ref[s], v, books, data.work_names, kind) for s, v in scores.items()}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = run(args.run_dir, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
