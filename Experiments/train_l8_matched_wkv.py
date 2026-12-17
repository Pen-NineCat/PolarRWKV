"""Restore only in/v/o to T4 in the four-level matched-gradient experiment."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile

from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import REPO_ROOT
from Diagnostics import diag_l8_matched_books as previous
from Experiments import train_l8_payload_mechanisms as base
from Experiments.train_long_pairs import LOCAL, need, read, run_logged, sha
from PolarRWKV.v1.quantizer import PolarSpikeQuantizer


NAME = "rwkv7-l8-matched-wkv-t4-s012-v1"
ARM = "matched_wkv_t4"
ROOT = LOCAL / NAME
OUT = ROOT / "runs"
SEEDS = base.SEEDS
REFS = {**previous.REFERENCES, previous.NAME: "8d531390499266d53001715b695aabca22f87d63815a92cc2d10f9bb4b7576a3"}
RESTORE = {"in_quant", "v_quant", "o_quant"}


def build_model(config, **shape):
    model = base.PayloadMechanismLM(**{k: v for k, v in config.items() if k != "name"}, **shape)
    restored = []
    for name, q in list(model.named_modules()):
        if name.split(".")[-1] in RESTORE:
            need(isinstance(q, base.MatchedQuantizer) and q.mode == "signed" and q.steps == 4,
                 "Unexpected temporal quantizer")
            original = PolarSpikeQuantizer(q.mode, steps=q.steps, param_shape=q.param_shape,
                                           use_center_bias=q.center_bias is not None, surrogate=q.surrogate,
                                           surr_alpha=q.surr_alpha, norm=q.norm)
            original.load_state_dict(q.state_dict(), strict=True)
            model.set_submodule(name, original)
            restored.append(name)
    need(len(restored) == model.n_layers * 3, "Unexpected number of restored sites")
    return model


def plan():
    for name, digest in REFS.items():
        need(sha(base.ARCHIVES / (name + ".zip")) == digest, "Unexpected reference: " + name)
    p = base.plan()
    with ZipFile(base.ARCHIVES / (base.NAME + ".zip")) as archive:
        prefix = f"Results/{base.NAME}/"
        need(p == json.loads(archive.read(prefix + "protocol.json")), "Unmatched training environment")
        for seed in SEEDS:
            ref = json.loads(archive.read(prefix + f"seed{seed}/{base.GRAD}/run.json"))
            need(ref["calibrated_state"] == p["reference_initial"][str(seed)], "Calibration mismatch")
    with ZipFile(base.ARCHIVES / (previous.NAME + ".zip")) as archive:
        books = json.loads(archive.read("protocol.json"))["books"]
        need(books == previous.wkv.books()[1], "Six-book corpus changed")
    with ZipFile(base.ARCHIVES / (previous.wkv.NAME + ".zip")) as archive:
        need(archive.read(f"Results/{previous.wkv.NAME}/source/Diagnostics/diag_l8_wkv_t4.py")
             == Path(previous.wkv.__file__).read_bytes(), "Book scoring code changed")
    config = dict(p["configs"][base.GRAD], name="L8_d256_matched_wkv_t4_goose")
    return dict(name=NAME, configs={ARM: config}, original=p["original"], seeds=list(SEEDS),
                source=sha(Path(__file__)), reference_initial=p["reference_initial"], refs=REFS,
                books=books, restore=sorted(RESTORE), baseline=base.GRAD,
                primary="WKV restoration minus matched baseline, test-256 Top-1 and six-book equal-weight Top-1",
                secondary="NLL, within-word, other, Top-5, internal validation weighted shift-add, 64 and 4K")


def load_run(p, seed):
    with patch.object(base, "OUT", OUT), patch.object(base, "build_model", build_model):
        return base.load_run(p, ARM, seed)


def train(p, seed):
    sample = base.trainer.sample_random_batch
    start = time.perf_counter()
    count = -1

    def progress(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 1 or count > 0 and count % 250 == 0:
            print(f"Batch {count} at {time.perf_counter()-start:.1f}s", flush=True)
        return sample(*args, **kwargs)

    with patch.object(base, "OUT", OUT), patch.object(base, "build_model", build_model), \
            patch.object(base.trainer, "sample_random_batch", progress):
        base.train(p, ARM, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=int, choices=SEEDS)
    args = parser.parse_args()
    base.configure()
    need(Path.cwd() == REPO_ROOT, "Run at PolarRWKV root")
    p = plan()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = OUT / "protocol.json"
    if not protocol.exists():
        _atomic_write_json(protocol, p)
    need(read(protocol) == p, "Protocol changed")
    if args.job is not None:
        train(p, args.job)
        return
    for seed in SEEDS:
        folder = OUT / f"seed{seed}" / ARM
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "run.json").exists():
            print(f"Training seed {seed}", flush=True)
            run_logged([sys.executable, "-u", "-m", "Experiments.train_l8_matched_wkv", "--job", str(seed)], folder)
        info, _ = load_run(p, seed)
        print(f"Verified seed {seed}, test256={100*info['record']['test_ctx']['acc']:.5f}%", flush=True)
    subprocess.run([sys.executable, "-u", "-m", "Diagnostics.diag_l8_matched_wkv"], check=True)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
