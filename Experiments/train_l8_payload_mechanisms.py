"""Paired L8 controls for payload gradients, initial calibration and training rate loss."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

import torch

from Benchmarks.ByteLM import prepare_corpus
from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import E1_DIR, REPO_ROOT
from Diagnostics.diag_l8_replay import FROZEN
from Experiments import train_lm_long as trainer
from Experiments.train_l8_ablation import BASES, SEEDS, SHAPE, baseline, configure
from Experiments.train_l8_payload_only import (
    ARCHIVES, ARM as PAYLOAD_ONLY, NAME as PAYLOAD_EXPERIMENT, calibration_digest,
)
from Experiments.train_long_pairs import COUNTS, LOCAL, need, read, run_logged, sha
from PolarRWKV.v1.model import PolarRWKV7LM
from PolarRWKV.v1.quantizer import ACTIVE_TARGET, RATE_TARGET, PolarSpikeQuantizer, _pos_kernel


NAME = "rwkv7-l8-payload-mechanisms-s012-v1"
OUT = LOCAL / NAME
PREDICTIONS = REPO_ROOT / "Docs/Results/PolarRWKV7_L8_发放值代理梯度与训练规则_实验协议.md"
PAYLOAD_SHA = "550a55035dd704dc5b498051668edc1c34bec5b2264c57189ee3107358e03b38"
GRAD, CAL, RATE = ("payload_matched", "payload_matched_cal", "payload_matched_rate")
ARMS = (GRAD, CAL, RATE)
QUEUE = [(GRAD, s) for s in SEEDS] + [(a, s) for s in SEEDS for a in
                                     ((CAL, RATE) if s % 2 == 0 else (RATE, CAL))]
PAYLOADS = {"signed": (0, 1, 2, 4, 8), "binary_sq": (0, 1, 4, 8, 16)}
SITES = {"embed_quant": "E", "in_quant": "in", "v_quant": "v", "o_quant": "o",
         "ffn_in_quant": "f1", "ffn_mid_quant": "f2", "deep_quant": "D"}


def payload_and_event_gradients(potential, signed, first_event, surrogate, alpha, levels, jumps):
    z = potential.abs() if signed else potential
    if surrogate in ("tri_unit", "tri_raw"):
        nearest = z.round().clamp(1.0, 4.0)
        peak = _pos_kernel(z - nearest, surrogate, alpha)
        weights = jumps[(nearest.long() - 1)]
        payload = peak * weights
        event = peak * (nearest == 1) if first_event else peak * 0.25
    else:
        peaks = _pos_kernel(z.unsqueeze(-1) - levels, surrogate, alpha)
        payload = (peaks * jumps).sum(-1)
        event = peaks[..., 0] if first_event else peaks.sum(-1) * 0.25
    return payload, event * potential.sign() if signed else event


class MatchedPayload(torch.autograd.Function):
    @staticmethod
    def forward(ctx, potential, codes, levels, jumps, signed, first_event, surrogate, alpha):
        ctx.save_for_backward(potential, levels, jumps)
        ctx.settings = signed, first_event, surrogate, alpha
        z = potential.abs() if signed else potential
        count = z.floor().clamp(0, 4)
        payload = codes[count.long()]
        if signed:
            payload = payload * potential.sign()
        event = (count > 0).to(potential.dtype) if first_event else count * 0.25
        return payload, event

    @staticmethod
    def backward(ctx, grad_payload, grad_event):
        potential, levels, jumps = ctx.saved_tensors
        p, e = payload_and_event_gradients(potential, *ctx.settings, levels, jumps)
        return grad_payload * p + grad_event * e, None, None, None, None, None, None, None


class MatchedQuantizer(PolarSpikeQuantizer):
    def __init__(self, source, first_calibration, first_event_target):
        super().__init__(source.mode, steps=source.steps, param_shape=source.param_shape,
                         use_center_bias=source.center_bias is not None, surrogate=source.surrogate,
                         surr_alpha=source.surr_alpha, norm=source.norm)
        need(self.steps == 4 and self.mode in PAYLOADS, "Unexpected payload quantizer")
        self.load_state_dict(source.state_dict(), strict=True)
        self.first_calibration = first_calibration
        self.first_event = first_event_target is not None
        self.rate_target = RATE_TARGET if first_event_target is None else first_event_target
        self.use_original_forward = False
        codes = torch.tensor(PAYLOADS[self.mode], dtype=torch.float32)
        self.register_buffer("payload_values", codes, persistent=False)
        self.register_buffer("threshold_levels", torch.arange(1.0, 5.0), persistent=False)
        self.register_buffer("payload_jumps", codes.diff(), persistent=False)

    def fit_values(self, raw_batches, *, target_rate=None):
        original = self.mode
        if self.first_calibration:
            self.mode = "spot" if original == "signed" else "pot"
        try:
            target = ACTIVE_TARGET if self.first_calibration else RATE_TARGET
            return super().fit_values(raw_batches, target_rate=target if target_rate is None else target_rate)
        finally:
            self.mode = original

    def forward(self, x, valid_mask, *, diagnostics=False, all_valid=False, invalid_mask=None):
        if self.use_original_forward:
            return super().forward(x, valid_mask, diagnostics=diagnostics, all_valid=all_valid,
                                   invalid_mask=invalid_mask)
        normalized = self._normalize(x, None)
        if self.center_bias is not None:
            normalized = normalized - self._broadcast_param(self.center_bias, normalized)
        scaled = normalized / self._broadcast_theta(normalized)
        if not all_valid:
            invalid = ~valid_mask if invalid_mask is None else invalid_mask
            while invalid.ndim < scaled.ndim:
                invalid = invalid.unsqueeze(-1)
            scaled = scaled.masked_fill(invalid, 0.0)
        signed = self.mode == "signed"
        payload, event = MatchedPayload.apply(scaled, self.payload_values, self.threshold_levels,
                                             self.payload_jumps, signed, self.first_event,
                                             self.surrogate, self.surr_alpha)
        stats = self._collect_stats(payload, event, scaled, valid_mask) if diagnostics else None
        if stats is not None and self.first_event:
            stats["steps"] = 1.0
        return payload, event, stats


class PayloadMechanismLM(PolarRWKV7LM):
    def __init__(self, *, first_calibration, first_event_targets, **kwargs):
        super().__init__(**kwargs)
        self.calibrated_state_sha256 = None
        for name, quantizer in list(self.named_modules()):
            site = SITES.get(name.split(".")[-1])
            if site is not None and isinstance(quantizer, PolarSpikeQuantizer):
                self.set_submodule(name, MatchedQuantizer(quantizer, first_calibration, first_event_targets.get(site)))
        need(sum(isinstance(q, MatchedQuantizer) for q in self.modules()) == 5 * self.n_layers + 2,
             "Unexpected quantizer layout")

    def calibrate(self, *args, **kwargs):
        quantizers = [q for q in self.modules() if isinstance(q, MatchedQuantizer)]
        for q in quantizers:
            q.use_original_forward = True
        try:
            result = super().calibrate(*args, **kwargs)
            self.calibrated_state_sha256 = calibration_digest(self)
            return result
        finally:
            for q in quantizers:
                q.use_original_forward = False


def build_model(config, **shape):
    return PayloadMechanismLM(**{k: v for k, v in config.items() if k != "name"}, **shape)


def reference():
    archive = ARCHIVES / f"{PAYLOAD_EXPERIMENT}.zip"
    need(sha(archive) == PAYLOAD_SHA, "Payload-only archive changed")
    prefix = f"Results/{PAYLOAD_EXPERIMENT}/"
    with ZipFile(archive) as z:
        comparison = json.loads(z.read(prefix + "paired.json"))
        initial = {str(seed): json.loads(z.read(prefix + f"seed{seed}/run.json"))["calibrated_state"]
                   for seed in SEEDS}
    return comparison, initial


def plan():
    original, pairs = baseline()
    old, initial = reference()
    need(all(old["rows"][str(s)][a] == pairs["rows"][str(s)][a] for s in SEEDS for a in BASES),
         "The experiments use different reference rows")
    configs = {arm: dict(original["configs"]["T4"], name=f"L8_d256_{arm}_goose",
                         first_calibration=arm == CAL, first_event_targets=
                         original["configs"]["K4_budget"]["site_rate_targets"] if arm == RATE else {})
               for arm in ARMS}
    return dict(name=NAME, configs=configs, queue=[list(x) for x in QUEUE], seeds=list(SEEDS), original=original,
                references=dict(baseline=FROZEN, payload_only=PAYLOAD_SHA), reference_hashes=pairs["hashes"],
                reference_initial=initial, predictions=sha(PREDICTIONS), source=sha(Path(__file__)))


def location(arm, seed):
    return OUT / f"seed{seed}" / arm


def check_calibration(plan_record, arm, seed, digest):
    base = plan_record["reference_initial"][str(seed)]
    need(bool(digest) and ((digest != base) if arm == CAL else (digest == base)),
         "Calibration changed outside the designated initialization arm")


def train(p, arm, seed):
    folder = location(arm, seed)
    need(not any((folder / k).exists() for k in ("best.pt", "run.json", "pending.pt")),
         "Inspect the existing checkpoint before restarting")
    args = dict(p["original"]["args"])
    args.pop("save_ckpt")
    args["device"] = torch.device(args["device"])
    streams = trainer.load_gutenberg_streams(E1_DIR)
    corpus = prepare_corpus(E1_DIR, load_test=True)
    calibrated = []

    def create(config, **shape):
        model = build_model(config, **shape)

        def verify_calibration(*cal_args, **cal_kwargs):
            result = PayloadMechanismLM.calibrate(model, *cal_args, **cal_kwargs)
            check_calibration(p, arm, seed, model.calibrated_state_sha256)
            calibrated.append(model.calibrated_state_sha256)
            return result

        model.calibrate = verify_calibration
        return model

    with patch.object(trainer, "build_lm", create):
        record = trainer.run_long_lm_arm(p["configs"][arm], streams, corpus, seed=seed,
                                        ckpt_path=folder / "pending.pt", **args)
    need(len(calibrated) == 1, "Unexpected number of calibrations")
    (folder / "pending.pt").rename(folder / "best.pt")
    _atomic_write_json(folder / "run.json", dict(record=record, checkpoint=sha(folder / "best.pt"),
                                               protocol=sha(OUT / "protocol.json"), calibrated_state=calibrated[0]))


def load_run(p, arm, seed):
    folder = location(arm, seed)
    info = read(folder / "run.json")
    need(info["protocol"] == sha(OUT / "protocol.json") and info["checkpoint"] == sha(folder / "best.pt"),
         "Unmatched protocol or checkpoint")
    check_calibration(p, arm, seed, info["calibrated_state"])
    rec, args = info["record"], p["original"]["args"]
    need(rec["seed"] == seed and rec["config"] == p["configs"][arm] and rec["n_params"] == 4628645,
         "Unexpected run settings")
    need(all(rec[k] == args[k] for k in (*SHAPE, "seq_len", "max_steps", "batch_size", "grad_accum", "lr",
                                       "weight_decay")), "Schedule mismatch")
    need([r["step"] for r in rec["history"]] == list(range(500, 5001, 500)), "Incomplete training")
    need(min(rec["history"], key=lambda r: r["val_nll"])["step"] == rec["best_step"], "Wrong checkpoint selection")
    for key, n in COUNTS.items():
        score = rec[key]
        need(score.get("n_tokens", score.get("n_targets")) == n, f"Incomplete score: {key}")
    state = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    need(all(state[k] == rec[k] for k in ("config", "seed", "best_step")), "Wrong checkpoint metadata")
    model = build_model(p["configs"][arm], seed=seed, **SHAPE)
    model.load_state_dict(state["best_model"], strict=True)
    return info, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--job", nargs=2, metavar=("ARM", "SEED"))
    args = parser.parse_args()
    configure()
    need(Path.cwd() == REPO_ROOT, "Run at the PolarRWKV root")
    p = plan()
    protocol = OUT / "protocol.json"
    if args.freeze and not protocol.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(protocol, p)
    need(protocol.exists() and read(protocol) == p, "Frozen protocol changed")
    if args.freeze:
        print(f"Frozen protocol SHA-256 {sha(protocol)}")
        return
    if args.job:
        arm, seed = args.job[0], int(args.job[1])
        need((arm, seed) in QUEUE, "Not a scheduled run")
        train(p, arm, seed)
        return
    from subprocess import run

    for arm, seed in QUEUE:
        folder = location(arm, seed)
        if not (folder / "run.json").exists():
            folder.mkdir(parents=True, exist_ok=True)
            print(f"Training {arm} seed {seed}", flush=True)
            run_logged([sys.executable, "-u", "-m", "Experiments.train_l8_payload_mechanisms", "--job",
                        arm, str(seed)], folder)
        info, _ = load_run(p, arm, seed)
        rec = info["record"]
        print(f"Verified {arm} seed {seed}, best step {rec['best_step']}, "
              f"test256={100 * rec['test_ctx']['acc']:.4f}%, NLL={rec['test_ctx']['nll']:.6f}", flush=True)
    run([sys.executable, "-u", "-m", "Diagnostics.diag_l8_payload_mechanisms"], check=True)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
