"""Summarize matched L8 payload training controls and verify their local archive."""

import csv
import hashlib
import math
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import REPO_ROOT
from Diagnostics.diag_long_pairs import flatten, paired
from Experiments import train_lm_long as trainer
from Experiments.train_l8_payload_mechanisms import (
    ARCHIVES, ARMS, BASES, CAL, GRAD, NAME, OUT, PAYLOAD_ONLY, PREDICTIONS, QUEUE, RATE, SEEDS,
    configure, load_run, location, plan, reference,
)
from Experiments.train_long_pairs import need, read, sha


REPORT = "PolarRWKV7_L8_发放值代理梯度与训练规则_三种子诊断.md"
ANALYSIS = OUT / "analysis"
CONTROL_PAIRS = ((GRAD, PAYLOAD_ONLY), (CAL, GRAD), (RATE, GRAD))
REFERENCE_PAIRS = ((PAYLOAD_ONLY, BASES[0]), (BASES[1], BASES[0]), (BASES[1], PAYLOAD_ONLY),
                   (GRAD, BASES[0]), (GRAD, BASES[1]), (CAL, BASES[1]), (RATE, BASES[1]))
ALL_ARMS = (*BASES, PAYLOAD_ONLY, *ARMS)
ACC = "test_ctx_acc_pct"
NLL = "test_ctx_nll"
COST = "shift_add_per_syn"


def audit(p):
    existing, _ = reference()
    rows = {seed: dict(existing["rows"][str(seed)]) for seed in SEEDS}
    streams = trainer.load_gutenberg_streams(load_test=False)
    x, y = trainer.build_non_overlapping_blocks(streams["internal_val"], 256)
    need(tuple(x.shape) == (4552, 256), "Unexpected internal validation blocks")
    device = torch.device("cuda")
    for arm, seed in QUEUE:
        info, model = load_run(p, arm, seed)
        path = location(arm, seed) / "audit.json"
        identity = dict(checkpoint=info["checkpoint"], source=sha(Path(__file__)), protocol=info["protocol"])
        if path.exists():
            result = read(path)
            need(result["identity"] == identity, "Stale audit")
        else:
            print(f"Full validation cost for {arm} seed {seed}", flush=True)
            score = trainer.evaluate_blocks(model.to(device), x, y, device, batch_size=32, collect_details=True,
                                            detail_batches=math.ceil(len(x) / 32))
            result = dict(identity=identity, score=score, row=flatten(arm, seed, info["record"], score))
            _atomic_write_json(path, result)
        need(0 < result["row"][COST] < 2, "Unexpected arithmetic cost")
        rows[seed][arm] = result["row"]
        del model
    return rows


def summarize(rows):
    keys = sorted(set(rows[0][BASES[0]]) - {"seed", "arm", "best_step"})
    means = {arm: {key: mean(rows[s][arm][key] for s in SEEDS) for key in keys} for arm in ALL_ARMS}
    comparisons = {}
    t, k = BASES
    for arm, base in (*CONTROL_PAIRS, *REFERENCE_PAIRS):
        values = {}
        for key in keys:
            stats = paired({s: {t: rows[s][base][key], k: rows[s][arm][key]} for s in SEEDS})
            values[key] = {n: v for n, v in stats.items() if n not in (*BASES, "delta_seeds12")}
        comparisons[f"{arm}-{base}"] = values
    gap = means[k][ACC] - means[PAYLOAD_ONLY][ACC]
    regained = comparisons[f"{GRAD}-{PAYLOAD_ONLY}"][ACC]["delta"]
    return dict(rows=rows, means=means, comparisons=comparisons, gradient_recovery_pp=regained,
                original_gap_pp=gap, gradient_recovery_pct=100 * regained / gap if gap > 0 else None,
                remainder_pp=gap - regained, protocol=sha(OUT / "protocol.json"))


def render(stats):
    av, pairs = stats["means"], stats["comparisons"]
    lines = ["# L8 发放值、代理梯度、校准与正则的三种子诊断", "",
             f"[事前冻结的对照协议]({PREDICTIONS.name})", "",
             "三个新增组各用种子 0、1、2。复用 T4、K4_budget 和仅改发放值的九个原检查点的指标。"
             "以下为三种子均值。移位加按 4,552 个完整内部验证窗审计。", "",
             "| 配置 | 验证 256 Top-1 | 测试 256 Top-1 | 测试 256 NLL | 测试 4K Top-1 | 非零率 | 每突触移位加 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ALL_ARMS:
        r = av[a]
        lines.append(f"| {a} | {r['val_ctx_acc_pct']:.4f}% | {r[ACC]:.4f}% | {r[NLL]:.6f} | "
                     f"{r['test_stream_4096_acc_pct']:.4f}% | {100*r['active_frac']:.2f}% | {r[COST]:.6f} |")
    lines += ["", "## 三个单变量配对", "",
              "准确率差为百分点。t 区间以种子配对差近似正态为前提。", "",
              "| 改动 | 256 Top-1 种子 0 / 1 / 2 | Top-1 均差 | 95% 配对 t 区间 | 精确 p | 256 NLL 均差 |"
              " 非零率差（百分点） | 每突触移位加差 |",
              "|---|---|---:|---|---:|---:|---:|---:|"]
    for (a, b), label in zip(CONTROL_PAIRS, ("更换载荷代理梯度", "只更换初始校准", "只更换训练发放率正则")):
        c = pairs[f"{a}-{b}"]
        metric = c[ACC]
        by_seed = " / ".join(f"{x:+.4f}" for x in metric["delta_by_seed"])
        ci = " / ".join(f"{x:+.4f}" for x in metric["t95"]) if metric["t95"] else "无变异"
        lines.append(f"| {label} | {by_seed} | {metric['delta']:+.4f} | {ci} | {metric['sign_flip_p']:.2f} | "
                     f"{c[NLL]['delta']:+.6f} | {100*c['active_frac']['delta']:+.3f} | {c[COST]['delta']:+.6f} |")
    lines += ["", "## 与 K4_budget 的关系", "",
              f"K4_budget 相对仅改发放值组的原始差距为 {stats['original_gap_pp']:+.4f} 个百分点。"
              f"只匹配梯度的变化为 {stats['gradient_recovery_pp']:+.4f} 个百分点，"
              f"余下差距为 {stats['remainder_pp']:+.4f} 个百分点。"]
    if stats["gradient_recovery_pct"] is not None:
        lines.append(f"匹配梯度对应原准确率差距的 {stats['gradient_recovery_pct']:.1f}%。"
                     "负值表示差距扩大，超过 100% 表示该组均值高于 K4_budget。")
    lines.extend(["", "| 配置减 K4_budget | 测试 256 Top-1（百分点） | 测试 256 NLL 差 | 移位加差 |",
                  "|---|---:|---:|---:|"])
    for arm in ARMS:
        diff = pairs[f"{arm}-{BASES[1]}"]
        lines.append(f"| {arm} | {diff[ACC]['delta']:+.4f} | {diff[NLL]['delta']:+.6f} | {diff[COST]['delta']:+.6f} |")
    lines += ["", "梯度匹配和只换正则组的初始化校准哈希逐种子与仅改发放值组一致。只换校准组的哈希均发生变化。"
              "训练后，各组的权重、阈值和命中位置都可能变化。切换正则时同时换了事件统计方式与目标值。",
              "K4_budget 的 f2 五档前向和逐层校准传播与本轮不同。三个单变量配对固定的条件不同，"
              "效果可能交互。三种子双侧精确符号翻转检验最小 p 值为 0.25。",
              "", f"本地归档为 `Results/archives/{NAME}.zip`。"]
    return "\n".join(lines) + "\n"


def save(p, stats):
    ANALYSIS.mkdir(exist_ok=True)
    _atomic_write_json(ANALYSIS / "paired.json", stats)
    old, _ = reference()
    _atomic_write_json(ANALYSIS / "reference.json", old)
    csv_path = ANALYSIS / "metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats["rows"][0][BASES[0]]))
        writer.writeheader()
        writer.writerows(stats["rows"][s][a] for s in SEEDS for a in ALL_ARMS)
    report = ANALYSIS / REPORT
    report.write_text(render(stats), encoding="utf-8", newline="\n")
    files = {f.relative_to(OUT).as_posix(): f for f in
             (OUT / "protocol.json", ANALYSIS / "paired.json", ANALYSIS / "reference.json", csv_path, report)}
    for arm, seed in QUEUE:
        for fn in ("best.pt", "run.json", "train.log", "audit.json"):
            path = location(arm, seed) / fn
            files[path.relative_to(OUT).as_posix()] = path
    sources = {"Experiments/train_l8_payload_mechanisms.py", "Experiments/train_l8_payload_only.py",
               "Experiments/train_l8_ablation.py", "Diagnostics/diag_l8_payload_mechanisms.py",
               "Diagnostics/diag_l8_replay.py", "Diagnostics/diag_long_pairs.py",
               "Tests/test_l8_payload_mechanisms.py", PREDICTIONS.relative_to(REPO_ROOT).as_posix()}
    sources.update(k for k in p["original"]["sources"]
                   if not k.startswith("PolarRWKV/") and (REPO_ROOT / k).is_file())
    files.update({f"source/{k}": REPO_ROOT / k for k in sources})
    sums = {k: sha(v) for k, v in sorted(files.items())}
    manifest = "".join(f"{v}  {k}\n" for k, v in sums.items()).encode()
    prefix = f"Results/{NAME}/"
    archive = ARCHIVES / f"{NAME}.zip"
    pending = archive.with_suffix(".zip.partial")

    def verify(path):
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
        verify(pending)
        pending.rename(archive)
    verify(archive)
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
    configure()
    p = plan()
    need(p == read(OUT / "protocol.json"), "Frozen protocol changed")
    save(p, summarize(audit(p)))


if __name__ == "__main__":
    main()
