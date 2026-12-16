"""L8 control changing only the emitted T4 payload after original calibration."""

import argparse
import ctypes
import hashlib
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from Benchmarks.ByteLM import prepare_corpus
from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import E1_DIR, REPO_ROOT, RESULTS_DIR
from Diagnostics.diag_long_pairs import flatten, paired
from Diagnostics.diag_l8_replay import FROZEN
from Experiments import train_lm_long as trainer
from Experiments.train_l8_ablation import BASES, SEEDS, SHAPE, baseline, configure
from Experiments.train_l8_wkv_t4 import NAME as PREVIOUS_NAME
from Experiments.train_long_pairs import COUNTS, LOCAL, need, read, run_logged, sha
from PolarRWKV.v1.model import PolarRWKV7LM
from PolarRWKV.v1.quantizer import PolarSpikeQuantizer


NAME = "rwkv7-l8-payload-only-s012-v1"
ARM = "T4_payload_only"
OUT = LOCAL / NAME
PREDICTIONS = REPO_ROOT / "Docs/Results/PolarRWKV7_L8_仅改发放值_实验协议.md"
REPORT = "PolarRWKV7_L8_仅改发放值_三种子结果.md"
ARCHIVES = RESULTS_DIR / "archives"


class PayloadMap(torch.autograd.Function):
    """Change the forward code with the identity Jacobian into the native T4 surrogate."""

    @staticmethod
    def forward(ctx, codes, squared):
        if squared:
            return torch.where(codes == 9, 8.0, codes)
        return torch.where(codes.abs() >= 3, 4 * codes - 8 * codes.sign(), codes)

    @staticmethod
    def backward(ctx, grad_codes):
        return grad_codes, None


class PayloadOnlyLM(PolarRWKV7LM):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.use_payload_map = True
        self.calibrated_state_sha256 = None
        for quantizer in self.modules():
            if isinstance(quantizer, PolarSpikeQuantizer) and quantizer.mode in ("signed", "binary_sq"):
                need(quantizer.steps == 4, "The payload maps require exactly four T4 thresholds")
                quantizer.register_forward_hook(self.remap)

    def remap(self, quantizer, args, output):
        if not self.use_payload_map:
            return output
        codes, events, stats = output
        # The old statistics for event count, nonzero fraction and signs still apply.
        if stats is not None:
            stats["double_cnt"] = 0.0
        return PayloadMap.apply(codes, quantizer.mode == "binary_sq"), events, stats

    def calibrate(self, *args, **kwargs):
        self.use_payload_map = False
        try:
            result = super().calibrate(*args, **kwargs)
            self.calibrated_state_sha256 = calibration_digest(self)
            return result
        finally:
            self.use_payload_map = True


def calibration_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.endswith((".rho", ".center_bias")):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def build_model(cfg, **shape):
    return PayloadOnlyLM(**{k: v for k, v in cfg.items() if k != "name"}, **shape)


def plan():
    original, pairs = baseline()
    cfg = {**original["configs"]["T4"], "name": "L8_d256_T4_payload_only_goose"}
    return dict(name=NAME, config=cfg, seeds=list(SEEDS), reference=FROZEN, original=original,
                reference_hashes=pairs["hashes"], predictions=sha(PREDICTIONS), source=sha(Path(__file__)),
                maps=dict(signed=[0, 1, 2, 4, 8], binary_sq=[0, 1, 4, 8, 16]),
                calibration="Original native T4 forward through all layers", local_backward="T4 identity")


def folder(seed):
    return OUT / f"seed{seed}"


def train(p, seed):
    path = folder(seed)
    need(not (path / "best.pt").exists() and not (path / "pending.pt").exists(),
         "An unfinished checkpoint exists; inspect before retrying")
    args = dict(p["original"]["args"])
    args.pop("save_ckpt")
    args["device"] = torch.device(args["device"])
    streams = trainer.load_gutenberg_streams(E1_DIR)
    corpus = prepare_corpus(E1_DIR, load_test=True)
    models = []

    def create(cfg, **shape):
        model = build_model(cfg, **shape)
        models.append(model)
        return model

    with patch.object(trainer, "build_lm", create):
        record = trainer.run_long_lm_arm(p["config"], streams, corpus, seed=seed, ckpt_path=path / "pending.pt", **args)
    need(len(models) == 1 and models[0].calibrated_state_sha256, "Calibration not recorded")
    (path / "pending.pt").rename(path / "best.pt")
    _atomic_write_json(path / "run.json", dict(record=record, checkpoint=sha(path / "best.pt"),
                                              protocol=sha(OUT / "protocol.json"),
                                              calibrated_state=models[0].calibrated_state_sha256))


def load_run(p, seed):
    path = folder(seed)
    info = read(path / "run.json")
    need(info["protocol"] == sha(OUT / "protocol.json") and info["checkpoint"] == sha(path / "best.pt"),
         "Checkpoint or training protocol changed")
    rec = info["record"]
    args = p["original"]["args"]
    need(rec["seed"] == seed and rec["config"] == p["config"] and rec["n_params"] == 4628645,
         "Unexpected seed, configuration, or parameter count")
    need(all(rec[k] == args[k] for k in (*SHAPE, "seq_len", "max_steps", "batch_size", "grad_accum", "lr",
                                       "weight_decay")), "Training schedule mismatch")
    need([r["step"] for r in rec["history"]] == list(range(500, 5001, 500)), "Incomplete training")
    need(min(rec["history"], key=lambda r: r["val_nll"])["step"] == rec["best_step"], "Wrong checkpoint selection")
    for key, n in COUNTS.items():
        score = rec[key]
        need(score.get("n_tokens", score.get("n_targets")) == n, f"Incomplete score: {key}")
    state = torch.load(path / "best.pt", weights_only=True, map_location="cpu")
    need(all(state[k] == rec[k] for k in ("config", "seed", "best_step")), "Wrong checkpoint metadata")
    model = build_model(p["config"], seed=seed, **SHAPE)
    model.load_state_dict(state["best_model"], strict=True)
    return info, model


def compare(p, pairs):
    val = trainer.load_gutenberg_streams(load_test=False)["internal_val"]
    x, y = trainer.build_non_overlapping_blocks(val, 256)
    need(tuple(x.shape) == (4552, 256), "Internal validation changed")
    device = torch.device("cuda")
    rows = {s: dict(pairs["rows"][str(s)]) for s in SEEDS}
    for seed in SEEDS:
        info, model = load_run(p, seed)
        path = folder(seed) / "audit.json"
        identity = dict(checkpoint=info["checkpoint"], source=p["source"])
        if path.exists():
            result = read(path)
            need(result["identity"] == identity, "Stale cost audit")
        else:
            print(f"Full validation cost for seed {seed}", flush=True)
            score = trainer.evaluate_blocks(model.to(device), x, y, device, batch_size=32, collect_details=True,
                                            detail_batches=math.ceil(len(x) / 32))
            row = flatten(ARM, seed, info["record"], score)
            result = dict(identity=identity, score=score, row=row)
            _atomic_write_json(path, result)
        rows[seed][ARM] = result["row"]
        del model
    keys = set(rows[0][ARM]) - {"arm", "seed", "best_step"}
    first, second = BASES
    effects = {ref: {key: paired({s: {first: rows[s][ref][key], second: rows[s][ARM][key]} for s in SEEDS})
                     for key in sorted(keys)} for ref in BASES}
    return dict(rows=rows, comparisons=effects, protocol=sha(OUT / "protocol.json"))


def save(p, results):
    _atomic_write_json(OUT / "paired.json", results)
    lines = ["# L8 仅改发放值的三种子结果", "", f"[训练前冻结的实验协议]({PREDICTIONS.name})", "",
             "三组训练使用原 T4 阈值校准与训练规则。完成校准后，用幂次码本替换前向发放值。"
             "T4 和 K4_budget 的配对指标来自原归档。算术量来自 4,552 个内部验证窗。", "",
             "| 对比 | 指标 | 种子 0 / 1 / 2 | 均差 | 95% 配对 t 区间 | 精确 p |",
             "|---|---|---|---:|---|---:|"]
    for ref, comparisons in results["comparisons"].items():
        for key, label in (("test_ctx_nll", "测试 256 NLL"), ("test_ctx_acc_pct", "测试 256 Top-1（百分点）"),
                           ("test_e1_64_acc_pct", "测试 64 Top-1（百分点）"),
                           ("test_stream_4096_acc_pct", "测试 4K Top-1（百分点）"),
                           ("shift_add_per_syn", "每突触移位加")):
            c = comparisons[key]
            by_seed = " / ".join(f"{d:+.6f}" for d in c["delta_by_seed"])
            ci = " / ".join(f"{d:+.6f}" for d in c["t95"]) if c["t95"] else "无变异"
            lines.append(f"| {ARM} − {ref} | {label} | {by_seed} | {c['delta']:+.6f} | {ci} | {c['sign_flip_p']:.2f} |")
    cost = results["comparisons"]["T4"]["shift_add_per_syn"]
    saving = 100 * (1 - cost[BASES[1]] / cost[BASES[0]])
    lines += ["", f"相对 T4 的每突触移位加节省为 **{saving:.2f}%**。"
              f"原 T4 为 {cost[BASES[0]]:.6f}，仅改载荷组为 {cost[BASES[1]]:.6f}。", "",
              "三个种子的精确双侧符号翻转检验最小 p 值为 0.25。报告中的区间依赖配对差近似正态。"
              "相同的局部代理梯度规则仍允许最终权重、阈值和触发率发生变化。", "",
              f"本地归档为 `Results/archives/{NAME}.zip`。"]
    report = OUT / REPORT
    report.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sources = ("Experiments/train_l8_payload_only.py", "Experiments/train_l8_ablation.py",
               "Experiments/train_l8_wkv_t4.py", "Diagnostics/diag_l8_replay.py", "Diagnostics/diag_long_pairs.py",
               "Tests/test_l8_payload_only.py", PREDICTIONS.relative_to(REPO_ROOT).as_posix())
    source_paths = set(sources)
    source_paths.update(k for k in p["original"]["sources"]
                        if not k.startswith("PolarRWKV/") and (REPO_ROOT / k).is_file())
    files = {f"source/{k}": REPO_ROOT / k for k in source_paths}
    files.update({k: OUT / k for k in ("protocol.json", "paired.json", REPORT)})
    for seed in SEEDS:
        files.update({f"seed{seed}/{k}": folder(seed) / k for k in ("best.pt", "run.json", "train.log", "audit.json")})
    sums = {k: sha(v) for k, v in sorted(files.items())}
    manifest = "".join(f"{v}  {k}\n" for k, v in sums.items()).encode()
    archive = ARCHIVES / f"{NAME}.zip"
    pending = archive.with_suffix(".zip.partial")
    prefix = f"Results/{NAME}/"

    def check(path):
        with ZipFile(path) as z:
            need(len(z.namelist()) == len(sums) + 1 and z.read(prefix + "SHA256SUMS.txt") == manifest,
                 "ZIP manifest differs")
            for key, digest in sums.items():
                need(hashlib.sha256(z.read(prefix + key)).hexdigest() == digest, f"ZIP member differs: {key}")

    if not archive.exists():
        with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            for k, path in sorted(files.items()):
                z.write(path, prefix + k)
            z.writestr(prefix + "SHA256SUMS.txt", manifest)
        check(pending)
        pending.rename(archive)
    check(archive)
    digest = sha(archive)
    sidecar = archive.with_suffix(".zip.sha256")
    if sidecar.exists():
        need(sidecar.read_text(encoding="ascii").split()[0] == digest, "Unexpected ZIP SHA-256")
    else:
        sidecar.write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    info = dict(file=archive.name, sha256=digest, bytes=archive.stat().st_size, verified=len(sums))
    _atomic_write_json(OUT / "archive.json", info)
    doc = REPO_ROOT / "Docs" / "Results" / REPORT
    if doc.exists():
        need(doc.read_text(encoding="utf-8") == report.read_text(encoding="utf-8"), "Existing report differs")
    else:
        doc.write_bytes(report.read_bytes())
    print("Verified archive", info, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--job", type=int, choices=SEEDS)
    args = parser.parse_args()
    configure()
    need(Path.cwd() == REPO_ROOT, "Run at the PolarRWKV root")
    p = plan()
    protocol = OUT / "protocol.json"
    if args.freeze:
        OUT.mkdir(parents=True, exist_ok=True)
        if not protocol.exists():
            _atomic_write_json(protocol, p)
        need(read(protocol) == p, "Frozen protocol differs")
        print(f"Frozen protocol SHA-256 {sha(protocol)}")
        return
    need(read(protocol) == p, "Training protocol changed")
    previous = read(LOCAL / PREVIOUS_NAME / "archive.json")
    need(sha(ARCHIVES / previous["file"]) == previous["sha256"], "WKV_T4 archive does not verify")
    if args.job is not None:
        train(p, args.job)
        return
    for seed in SEEDS:
        path = folder(seed)
        if not (path / "run.json").exists():
            path.mkdir(parents=True, exist_ok=True)
            print(f"Training {ARM} seed {seed}", flush=True)
            run_logged([sys.executable, "-u", "-m", "Experiments.train_l8_payload_only", "--job", str(seed)], path)
        info, _ = load_run(p, seed)
        print(f"Verified {ARM} seed {seed}, best step {info['record']['best_step']}", flush=True)
    _, pairs = baseline()
    save(p, compare(p, pairs))


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
