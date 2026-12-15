"""Check all six L8 runs, pool paired metrics, audit payloads and verify a local archive."""

import csv
import hashlib
import itertools
import math
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZIP_DEFLATED, ZipFile

from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import REPO_ROOT, RESULTS_DIR
from Experiments.train_long_pairs import (
    ARMS, COUNTS, NAME, ROOT, SEED0, need, paths, protocol, read, sha, validate,
)

REPORT = "PolarRWKV7_L8_K4_budget与T4三种子配对复验.md"
SEEDS = (0, 1, 2)
T4, K4 = ARMS
BUCKETS = ("0_64", "64_256", "256_512", "512_1024", "1024_2048", "2048_4096")


def paired(values):
    """Seed is the unit of replication. The interval assumes normal paired differences."""
    need(set(values) == set(SEEDS), "Require exactly seeds 0, 1, 2")
    need(all(set(row) == set(ARMS) for row in values.values()), "Incomplete pair")
    t, k = ([values[s][a] for s in SEEDS] for a in ARMS)
    diff = [b - a for a, b in zip(t, k)]
    need(all(map(math.isfinite, diff)), "Non-finite paired value")
    avg, sd = mean(diff), stdev(diff)
    obs = abs(math.fsum(diff))
    extreme = sum(abs(math.fsum(x * s for x, s in zip(diff, signs))) >= obs
                  for signs in itertools.product((-1, 1), repeat=3))
    radius = 4.302652729696142 * sd / math.sqrt(3)
    return dict(T4=mean(t), K4_budget=mean(k), delta=avg, delta_by_seed=diff, paired_sd=sd,
                delta_seeds12=mean(diff[1:]), sign_flip_p=extreme / 8,
                t95=[avg - radius, avg + radius] if sd else None)


def aggregate(rows):
    def stat(key):
        return paired({s: {a: rows[s][a][key] for a in ARMS} for s in SEEDS})

    stats = {key: stat(key) for key in rows[0][T4] if key not in ("seed", "arm")}
    cost = stats["shift_add_per_syn"]
    stats["saving_pct"] = 100 * (1 - cost[K4] / cost[T4])
    stats["saving_pct_by_seed"] = [100 * (1 - rows[s][K4]["shift_add_per_syn"] /
                                          rows[s][T4]["shift_add_per_syn"]) for s in SEEDS]
    return stats


def flatten(arm, seed, rec, score):
    need(score["n_tokens"] == COUNTS["val_ctx"] and score["n_blocks"] == 4552, "Short audit")
    result = {"seed": seed, "arm": arm, "best_step": rec["best_step"], **score["graded"]}
    for field in COUNTS:
        result[field + "_nll"] = rec[field]["nll"]
        result[field + "_acc_pct"] = 100 * rec[field]["acc"]
    buckets = rec["test_stream_4096"]["buckets"]
    need(sum(buckets[k]["n_tokens"] for k in BUCKETS) == COUNTS["test_stream_4096"], "Missing bucket")
    for key in BUCKETS:
        result["stream_" + key + "_nll"] = buckets[key]["nll"]
        result["stream_" + key + "_acc_pct"] = 100 * buckets[key]["acc"]
    return result


def audit(records, hashes):
    import torch
    from Experiments.budget import build_lm
    from Experiments.train_lm_long import build_non_overlapping_blocks, evaluate_blocks, load_gutenberg_streams

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    streams = load_gutenberg_streams(load_test=False)
    x, y = build_non_overlapping_blocks(streams["internal_val"], 256)
    need(x.shape == (4552, 256), "Unexpected validation shape")
    original = read(SEED0[K4] / "full_val_cost.json")
    scores = {s: {} for s in SEEDS}
    for s, a in itertools.product(SEEDS, ARMS):
        rec = records[s][a]
        dest = ROOT / a / f"seed{s}" / "full_val_cost.json"
        if s == 0:
            score = original[a]
        elif dest.exists():
            checked = read(dest)
            need(checked["hashes"] == hashes[s][a] and checked["audit_sha256"] == sha(Path(__file__)),
                 f"Stale audit: {dest}")
            score = checked["score"]
        else:
            state = torch.load(paths(a, s, rec["config"])[1], weights_only=True, map_location="cpu")
            model = build_lm(rec["config"], **{k: rec[k] for k in
                             ("n_layers", "width", "heads", "ff_width", "vocab_size", "seed")})
            model.load_state_dict(state["best_model"], strict=True)
            score = evaluate_blocks(model.to(device), x, y, device, batch_size=32,
                                    collect_details=True, detail_batches=math.ceil(len(x) / 32))
            del model
            score["checkpoint_sha256"] = hashes[s][a]["checkpoint"]
            score["delta_nll"] = score["nll"] - rec["val_ctx"]["nll"]
            score["delta_pp"] = 100 * (score["acc"] - rec["val_ctx"]["acc"])
            _atomic_write_json(dest, dict(hashes=hashes[s][a], audit_sha256=sha(Path(__file__)), score=score))
        need(score["checkpoint_sha256"] == hashes[s][a]["checkpoint"], "Wrong cost checkpoint")
        need(0 < score["graded"]["shift_add_per_syn"] <= 2, "Invalid shift-add audit")
        scores[s][a] = score
        print(f"{a} seed {s} full validation shift-add {score['graded']['shift_add_per_syn']:.7f}", flush=True)
    return scores


def report(stats, rows, scores):
    lines = ["# L8 Goose 的 K4_budget 与 T4 三种子配对复验", "",
             "种子 0 复用既有结果，种子 1、2 按原协议补跑。每个种子内两种模型使用相同的校准样本与训练批次。"
             "差值均为 K4_budget 减 T4。准确率差单位为百分点，NLL 单位为每个目标字节的 nats。", "",
             "## 完整评估", "",
             "| 数据与上下文 | T4 NLL | K4_budget NLL | NLL 差 | T4 准确率 | K4_budget 准确率 | 准确率差 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    labels = {"test_e1_64": "测试 E1 64", "test_ctx": "测试 256", "test_stream_4096": "测试 4K 流式",
              "val_e1_64": "验证 E1 64", "val_ctx": "验证 256", "val_stream_4096": "验证 4K 流式"}
    for key, label in labels.items():
        n, a = stats[key + "_nll"], stats[key + "_acc_pct"]
        lines.append(f"| {label} | {n[T4]:.6f} | {n[K4]:.6f} | {n['delta']:+.6f} | "
                     f"{a[T4]:.4f}% | {a[K4]:.4f}% | {a['delta']:+.4f} |")
    lines += ["", "## 同种子测试差值", "",
              "| 种子 | 最佳步 T4 / K4_budget | 64 准确率差 | 256 准确率差 | 4K 准确率差 | 4K NLL 差 | 移位加节省 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for s in SEEDS:
        diffs = " | ".join(f"{stats[k + '_acc_pct']['delta_by_seed'][s]:+.4f}" for k in list(labels)[:3])
        lines.append(f"| {s} | {rows[s][T4]['best_step']} / {rows[s][K4]['best_step']} | {diffs} | "
                     f"{stats['test_stream_4096_nll']['delta_by_seed'][s]:+.6f} | "
                     f"{stats['saving_pct_by_seed'][s]:.2f}% |")
    lines += ["", "| 测试指标 | 新增两对均差 | 三对均差 | 配对差标准差 | 均差的 95% t 区间 | 双侧符号翻转 p |",
              "|---|---:|---:|---:|---:|---:|"]
    for key in list(labels)[:3]:
        for field, suffix in (("nll", "NLL"), ("acc_pct", "准确率")):
            row = stats[key + "_" + field]
            interval = ", ".join(f"{x:+.6f}" for x in row["t95"]) if row["t95"] else "无变异"
            lines.append(f"| {labels[key]} {suffix} | {row['delta_seeds12']:+.6f} | {row['delta']:+.6f} | "
                         f"{row['paired_sd']:.6f} | {interval} | {row['sign_flip_p']:.2f} |")
    lines += ["", "统计单位为同种子训练对。t 区间假设配对差近似正态。三个种子只有 8 种符号组合，"
              "双侧符号翻转检验最小 p 为 0.25。不能由这三对确认领先或等效，也不能把窗口或字节当作独立训练重复。", "",
              "## 4K 流式测试分段", "",
              "| 位置区间 | T4 NLL | K4_budget NLL | NLL 差 | 准确率差 |", "|---|---:|---:|---:|---:|"]
    for bucket in BUCKETS:
        n, a = (stats["stream_" + bucket + "_" + field] for field in ("nll", "acc_pct"))
        lines.append(f"| {bucket.replace('_', '–')} | {n[T4]:.6f} | {n[K4]:.6f} | "
                     f"{n['delta']:+.6f} | {a['delta']:+.4f} |")
    cost = stats["shift_add_per_syn"]
    peak = max(abs(scores[s][a]["delta_pp"]) for s in SEEDS for a in ARMS)
    lines += ["", "## 载荷与复现", "",
              f"完整验证集共 4,552 个长度 256 的窗口。按突触加权，每突触移位加项数均值从 T4 的 "
              f"{cost[T4]:.6f} 到 K4_budget 的 {cost[K4]:.6f}，按均值之比估算节省 "
              f"{stats['saving_pct']:.2f}%。未测实际硬件加速或能耗。全量诊断与原评分路径的准确率最大绝对偏差为 "
              f"{peak:.5f} 个百分点。表中精度取原评分，全量诊断只用于估算运算量。", "",
              "两臂各 4,628,645 参数，8 层，宽 256，4 头，FFN 512。训练长度 256，有效批量 32，"
              "每步累积两次，5,000 步。每 500 步按同一批 1,024 个验证窗的 NLL 选点。"
              "固定 K4_budget 七个目标，未按测试结果调参。4K 推理每 256 个 token 延续一次状态。", "",
              "种子 0 的 T4 来自拆分前的原始 L8 归档，保留原源码哈希。其余训练使用 PRTS v0.2.0 "
              "的冻结 v1 算子与 v2 预设。种子 0 的两臂和四次新训练都按同一全量诊断口径统计。", "",
              "实验代码标签为 `rwkv7-l8-paired-v2-s012-r1`。在 PolarRWKV 根目录使用 "
              "`uv run --locked python -m Experiments.train_long_pairs`，需备妥 E1 数据及两份种子 0 原始结果。"
              "已完成的训练按哈希复核后复用。", "",
              f"本地归档为 `Results/archives/{NAME}.zip`，内含各臂摘要、六个检查点、训练协议、诊断统计、"
              "逐种子 CSV、汇总 JSON 和 SHA-256 清单。语料和虚拟环境不在包内。"]
    return "\n".join(lines) + "\n"


def verify_archive(path, expected=None):
    with ZipFile(path) as bundle:
        names = bundle.namelist()
        need(len(names) == len(set(names)), "Duplicate archive paths")
        prefix = f"Results/{NAME}/"
        manifest = prefix + "SHA256SUMS.txt"
        entries = bundle.read(manifest).decode().splitlines()
        sums = {prefix + item[66:]: item[:64] for item in entries}
        need(len(sums) == len(entries) and set(names) == set(sums) | {manifest}, "Missing archive entries")
        if expected is not None:
            need(sums == expected, "Archive content differs from current inputs")
        for key, digest in sums.items():
            need(".." not in Path(key).parts and hashlib.sha256(bundle.read(key)).hexdigest() == digest,
                 f"Archive SHA-256 mismatch: {key}")
    return len(sums)


def archive(files, directory):
    """Write a new ZIP, verify each member before publishing, and retain a separate digest."""
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / (NAME + ".zip")
    temp = directory / (NAME + ".zip.partial")
    prefix = f"Results/{NAME}/"
    sums = {prefix + key: sha(path) for key, path in sorted(files.items())}
    if not dest.exists():
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
            for key, path in sorted(files.items()):
                bundle.write(path, prefix + key)
            bundle.writestr(prefix + "SHA256SUMS.txt", "".join(
                f"{v}  {k[len(prefix):]}\n" for k, v in sums.items()))
        verify_archive(temp, sums)
        temp.rename(dest)
    count = verify_archive(dest, sums)
    checksum = sha(dest)
    sidecar = dest.with_suffix(".zip.sha256")
    if sidecar.exists():
        need(sidecar.read_text().split()[0] == checksum, "Existing ZIP digest mismatch")
    else:
        sidecar.write_text(f"{checksum}  {dest.name}\n", encoding="ascii")
    return {"file": dest.name, "bytes": dest.stat().st_size, "sha256": checksum, "entries_verified": count}


def main():
    plan = read(ROOT / "paired_protocol.json")
    need(plan == protocol(), "Changed run environment")
    hashes = {s: {} for s in SEEDS}
    records = {s: {} for s in SEEDS}
    files = {"paired_protocol.json": ROOT / "paired_protocol.json",
             "seed0/full_val_cost.json": SEED0[K4] / "full_val_cost.json",
             "seed0/K4_budget/protocol.json": SEED0[K4] / "protocol.json"}
    # The first T4 run predates the change to stage logs outside empty run directories.
    original = ROOT / "initial-launch"
    if original.exists():
        old = read(original / "paired_protocol.json")
        key = "Experiments/train_long_pairs.py"
        need(old["sources"][key] == sha(original / "train_long_pairs.py"), "Original launcher changed")
        old["sources"][key] = plan["sources"][key]
        need(old == plan, "Training protocol changed between launches")
        for name in ("paired_protocol.json", "train_long_pairs.py", "k4-startup.log"):
            files["initial-launch/" + name] = original / name
    for s, a in itertools.product(SEEDS, ARMS):
        rec, digests = validate(plan, a, s)
        summary, ckpt = paths(a, s, rec["config"])
        prefix = f"seed{s}/{a}/"
        files[prefix + summary.name] = summary
        files[prefix + ckpt.name] = ckpt
        if s:
            need(read(summary.parent / "verified.json") == digests, "Training artifacts changed")
            for extra in ["verified.json", "train.log"] + (["protocol.json"] if a == K4 else []):
                files[prefix + extra] = summary.parent / extra
        hashes[s][a], records[s][a] = digests, rec
    scores = audit(records, hashes)
    for s, a in itertools.product(SEEDS[1:], ARMS):
        files[f"seed{s}/{a}/full_val_cost.json"] = ROOT / a / f"seed{s}" / "full_val_cost.json"
    rows = {s: {a: flatten(a, s, records[s][a], scores[s][a]) for a in ARMS} for s in SEEDS}
    stats = aggregate(rows)
    output = ROOT / "analysis"
    output.mkdir(exist_ok=True)
    report_path = output / REPORT
    report_path.write_text(report(stats, rows, scores), encoding="utf-8", newline="\n")
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0][T4]))
        writer.writeheader()
        writer.writerows(rows[s][a] for s in SEEDS for a in ARMS)
    _atomic_write_json(output / "paired.json", dict(hashes=hashes, rows=rows, stats=stats,
                                                   protocol_sha256=sha(ROOT / "paired_protocol.json"),
                                                   audit_sha256=sha(Path(__file__))))
    for name in (REPORT, "paired.json", "metrics.csv"):
        files["analysis/" + name] = output / name
    for key in [*plan["sources"], "Diagnostics/diag_long_pairs.py", "Diagnostics/diag_budget_long.py",
                "Benchmarks/__init__.py", "Experiments/__init__.py", "Diagnostics/__init__.py",
                "Tests/test_long_pairs.py", ".python-version", "LICENSE.txt"]:
        if not key.startswith("PolarRWKV/") and not key.endswith((".pt", ".json")):
            files["source/" + key] = REPO_ROOT / key
    info = archive(files, RESULTS_DIR / "archives")
    _atomic_write_json(ROOT / "archive.json", info)
    dest = REPO_ROOT / "Docs" / "Results" / REPORT
    if dest.exists():
        need(dest.read_text(encoding="utf-8") == report_path.read_text(encoding="utf-8"),
             "Existing report differs, retaining both copies")
    else:
        dest.write_bytes(report_path.read_bytes())
    print("Verified archive", info, flush=True)
    print("4K NLL", stats["test_stream_4096_nll"], flush=True)
    print("4K accuracy", stats["test_stream_4096_acc_pct"], flush=True)
    print("Shift-add saving %", stats["saving_pct"], flush=True)


if __name__ == "__main__":
    import os
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    main()
