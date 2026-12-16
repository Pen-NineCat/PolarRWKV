"""Analyze nine new L8 runs and six archived baselines. No refitting or test selection."""

import csv
import hashlib
import math
import re
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from Benchmarks.ByteLM import BYTE_OFFSET
from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import REPO_ROOT, RESULTS_DIR
from Diagnostics.diag_l8_gap import kind
from Diagnostics.diag_l8_letters import annotate, training_words, word_features
from Diagnostics.diag_l8_replay import FROZEN, file_id, labels, replay
from Diagnostics.diag_long_pairs import flatten, paired
from Experiments.train_l8_ablation import (
    ARMS, BASES, NAME, OUT, QUEUE, REPLAY, SEEDS, baseline, configure, location, plan, validate,
)
from Experiments.train_lm_long import build_non_overlapping_blocks, evaluate_blocks, load_gutenberg_streams
from Experiments.train_long_pairs import need, read, sha


REPORT = "PolarRWKV7_L8_三位点消融与双基线三种子配对.md"
GROUPS = (*BASES, *ARMS)
ANALYSIS = OUT / "analysis"
COST = "shift_add_per_syn"
TARGET = "test_ctx_acc_pct"
SPLITS = {"val": "internal_val", "test": "heldout_test"}


def masks(docs, encode):
    y, book = labels(256, docs)
    features = np.concatenate([annotate(stream, encode)[:(book == i).sum()] for i, (_, stream) in enumerate(docs)])
    inside = kind(y, book) == 0
    need(np.array_equal(inside, features[:, 0] > 0), "Word mask alignment")
    case = np.zeros(len(y), dtype=bool)
    for i in range(len(docs)):
        start = np.flatnonzero(book == i)[0]
        raw = (y[book == i] - BYTE_OFFSET).astype("uint8").tobytes()
        for m in re.finditer(rb"(?i)(?<![A-Za-z])martians?(?![A-Za-z])", raw):
            case[start + m.start() + 1:start + m.end()] = True
    parts = {"inside": inside, "other": ~inside, "rare_inside": inside & (features[:, 3] < 10),
             "long_inside": features[:, 0] >= 5, "without_martian": ~case}
    parts.update({b: book == i for i, (b, _) in enumerate(docs)})
    return y, parts


def byte_metrics(row, data, split, groups):
    y, parts = groups
    need(np.array_equal(y, data["y"]), "Mismatched target stream")
    correct, top5 = data["rank"] == 1, data["rank"] <= 5
    key = split + "_ctx_"
    need(abs(100 * correct.mean() - row[key + "acc_pct"]) < 1e-9, "Replayed hits differ")
    need(abs(data["nll"].mean(dtype=np.float64) - row[key + "nll"]) < 1e-6, "Replayed NLL differs")
    metrics = {key + "top5": float(100 * top5.mean())}
    for name, mask in parts.items():
        metrics[key + name] = float(100 * correct[mask].mean())
        metrics[key + name + "_weighted"] = float(100 * (correct & mask).mean())
    return metrics


def reference_rows(pairs, groups):
    meta = read(REPLAY / "replay.json")
    rows = {s: {} for s in SEEDS}
    for s in SEEDS:
        for arm in BASES:
            row = dict(pairs["rows"][str(s)][arm])
            for split in SPLITS:
                key = file_id(256, split, s, arm)
                path = REPLAY / (key + ".npz")
                need(sha(path) == meta["runs"][key]["sha256"], "Unmatched reference byte cache")
                with np.load(path) as data:
                    row.update(byte_metrics(row, data, split, groups[split]))
            rows[s][arm] = row
    return rows


def audit(p, streams, groups, rows):
    x, y = build_non_overlapping_blocks(streams["internal_val"], 256)
    need(tuple(x.shape) == (4552, 256), "Validation blocks changed")
    device = torch.device("cuda")
    for s, a in QUEUE:
        folder = location(s, a)
        rec, model = validate(p, s, a)
        output = folder / "audit.json"
        identity = dict(run_sha256=sha(folder / "run.json"), source=sha(Path(__file__)))
        if output.exists():
            doc = read(output)
            need(doc["identity"] == identity, "Stale audit")
        else:
            model.to(device).eval()
            print(f"Full validation audit {a} seed {s}", flush=True)
            score = evaluate_blocks(model, x, y, device, batch_size=32, collect_details=True,
                                    detail_batches=math.ceil(len(x) / 32))
            row = flatten(a, s, rec, score)
            need(0 < row[COST] <= 2, "Invalid graded cost")
            for split, key in SPLITS.items():
                data = replay(model, 256, streams[key], None, split == "val", device)
                row.update(byte_metrics(row, data, split, groups[split]))
            doc = dict(identity=identity, row=row, full_validation=score,
                       diagnostic_delta_pp=100 * (score["acc"] - rec["val_ctx"]["acc"]),
                       diagnostic_delta_nll=score["nll"] - rec["val_ctx"]["nll"])
            _atomic_write_json(output, doc)
        rows[s][a] = doc["row"]
        del model
        print(f"{a} seed {s} shift-add={doc['row'][COST]:.6f}", flush=True)


def contrast(rows, arm, ref, key):
    # The original statistics helper takes the reference in its first slot.
    stat = paired({s: {BASES[0]: rows[s][ref][key], BASES[1]: rows[s][arm][key]} for s in SEEDS})
    return {k: v for k, v in stat.items() if k not in (*BASES, "delta_seeds12")}


def analyze(rows):
    keys = set(rows[0][BASES[0]]) - {"seed", "arm", "best_step"}
    for s in SEEDS:
        need(set(rows[s]) == set(GROUPS), "Incomplete seed")
        for a in GROUPS:
            row = rows[s][a]
            need(row["seed"] == s and row["arm"] == a, "Swapped labels")
            need(all(math.isfinite(row[k]) for k in keys) and row[COST] > 0, "Invalid measurement")
    avgs = {a: {k: mean(rows[s][a][k] for s in SEEDS) for k in sorted(keys)} for a in GROUPS}
    comps = {}
    for arm in ARMS:
        comps[arm] = {}
        for ref in BASES:
            comp = {k: contrast(rows, arm, ref, k) for k in sorted(keys)}
            comp["saving_pct"] = 100 * (1 - avgs[arm][COST] / avgs[ref][COST])
            comp["saving_by_seed"] = [100 * (1 - rows[s][arm][COST] / rows[s][ref][COST]) for s in SEEDS]
            comps[arm][ref] = comp
    return dict(means=avgs, contrasts=comps, rows=rows)


def render(stats, groups, max_drift):
    av, cp = stats["means"], stats["contrasts"]
    lines = ["# L8 Goose 位点消融与双基线三种子配对", "",
             "复用 T4、K4_budget 各三个检查点，三个消融组分别从头训练种子 0、1、2。主指标为 256 窗口测试 Top-1。"
             "下文差值均为消融减同种子基线，准确率差以百分点计。NLL 单位为每目标字节的 nats。", "",
             "| 组别 | 恢复 T4 的位点 | 保留幂次载荷的位点 |",
             "|---|---|---|",
             "| D_T4 | D | E、in、v、o、f1、f2 |",
             "| FFN_T4 | f1、f2 | E、in、v、o、D |",
             "| WKV_only | E、f1、f2、D | in、v、o |", "",
             "r、k 始终为四步二值。各位点同步恢复 T4 编码、模式匹配代理梯度、校准和 0.20 逐步正则目标。"
             "仍用幂次载荷的位点沿用 K4_budget 原目标。D_T4、FFN_T4 分别与 K4_budget 对比可看局部恢复效应，"
             "WKV_only 与 T4 对比可看时序混合分支整体改用 SPoT 的效应。三组无法拆分全部交互作用。", "",
             "## 六种评估的三种子均值", "",
             "| 组别 | 集合 | 64 准确率 | 256 准确率 | 4K 准确率 | 64 NLL | 256 NLL | 4K NLL |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for split, label in (("test", "测试"), ("val", "验证")):
        for arm in GROUPS:
            r = av[arm]
            keys = [split + "_" + k for k in ("e1_64", "ctx", "stream_4096")]
            cells = [f"{r[k + '_acc_pct']:.4f}%" for k in keys] + [f"{r[k + '_nll']:.6f}" for k in keys]
            lines.append("| " + " | ".join([arm, label] + cells) + " |")
    lines += ["", "## 配对差值", "",
              "| 消融 | 基线 | 256 种子 0 / 1 / 2 | 256 均差 | 配对标准差 | 均差 95% t 区间 | 64 均差 | 4K 均差 |",
              "|---|---|---|---:|---:|---|---:|---:|"]
    for arm in ARMS:
        for ref in BASES:
            c = cp[arm][ref]
            a = c[TARGET]
            delta = " / ".join(f"{v:+.4f}" for v in a["delta_by_seed"])
            ci = ", ".join(f"{v:+.4f}" for v in a["t95"]) if a["t95"] else "无变异"
            lines.append(f"| {arm} | {ref} | {delta} | {a['delta']:+.4f} | {a['paired_sd']:.4f} | {ci} | "
                         f"{c['test_e1_64_acc_pct']['delta']:+.4f} | {c['test_stream_4096_acc_pct']['delta']:+.4f} |")
    lines += ["", "统计单位是训练种子。t 区间假设配对差近似正态，未校正多重比较。只有三对，双侧精确符号翻转检验最小 p 为 0.25。"
              "各对比共享基线，相邻窗口和重复字节不计作独立重复。", "",
              "## 词内排序与算术开销", "",
              "| 组别 | 测试 256 Top-5 | 词内 Top-1 | 低频词内 Top-1 | 每突触移位加 | 比 T4 节省 | 比 K4_budget 节省 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in GROUPS:
        r = av[arm]
        save = [100 * (1 - r[COST] / av[b][COST]) for b in BASES]
        lines.append(f"| {arm} | {r['test_ctx_top5']:.4f}% | {r['test_ctx_inside']:.4f}% | "
                     f"{r['test_ctx_rare_inside']:.4f}% | {r[COST]:.6f} | {save[0]:+.2f}% | {save[1]:+.2f}% |")
    g = groups["test"][1]
    lines += ["", f"连续 ASCII 字母视为一个词。测试 256 有 {int(g['inside'].sum()):,} 个非首字母位置，"
              f"其中 {int(g['rare_inside'].sum()):,} 个属于在训练书目中按小写完整拼写出现 0–9 次的词。"
              "以下两项贡献按全部测试目标归一化，相加得到 256 准确率均差。", "",
              "| 消融 | 基线 | 词内贡献 | 其他贡献 | 排除 Martian 和 Martians 词内位置后的准确率差 | 256 NLL 差 |",
              "|---|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        for ref in BASES:
            c = cp[arm][ref]
            lines.append(f"| {arm} | {ref} | {c['test_ctx_inside_weighted']['delta']:+.4f} | "
                         f"{c['test_ctx_other_weighted']['delta']:+.4f} | {c['test_ctx_without_martian']['delta']:+.4f} | "
                         f"{c['test_ctx_nll']['delta']:+.6f} |")
    lines += ["", "按全部 4,552 个验证窗的实际分级载荷和突触权重估算移位加，节省比例按均值之比计算。"
              f"新增模型的全诊断路径与原评分路径准确率最大偏差为 {max_drift:.5f} 个百分点，精度统一采用原路径。"
              "估算不代表设备加速或节能。", "", "## 复现与边界", "",
              "每个模型 4,628,645 参数。L8、宽 256、4 头、FFN 512。训练窗 256，批量 32，梯度累积 2，"
              "5,000 步，学习率 0.0015，权重衰减 0.05，正则权重 0.50，确定性 CUDA FP32。"
              "按每 500 步固定 1,024 个验证窗上的最低 NLL 选点。测试书目在上轮诊断中已查看，属于探索性复验。", "",
              "本地实验标签为 `rwkv7-l8-ablation-s012-v1`，PRTS v0.2.0。"
              "复跑需 E1、原配对实验环境及逐字节基线缓存。先按原诊断的命令准备缓存，然后在 PolarRWKV 根目录运行 "
              "`uv run --locked python -m Experiments.train_l8_ablation`。已完成的作业按哈希检查后复用。", "",
              f"新增归档 `Results/archives/{NAME}.zip` 含九个新检查点、训练日志、诊断、基线统计、逐种子 CSV、"
              "配对 JSON、训练和分析脚本。六个原检查点保留在原始配对归档中，SHA-256 为 "
              f"`{FROZEN}`。"]
    return "\n".join(lines) + "\n"


def archive(files, directory):
    directory.mkdir(exist_ok=True, parents=True)
    dest = directory / (NAME + ".zip")
    pending = directory / (NAME + ".zip.partial")
    prefix = f"Results/{NAME}/"
    sums = {prefix + k: sha(path) for k, path in sorted(files.items())}
    manifest = "".join(f"{v}  {k[len(prefix):]}\n" for k, v in sums.items()).encode()

    def verify(path):
        with ZipFile(path) as z:
            names = z.namelist()
            need(len(names) == len(sums) + 1 and z.read(prefix + "SHA256SUMS.txt") == manifest,
                 "Unexpected archive contents")
            for key, digest in sums.items():
                need(hashlib.sha256(z.read(key)).hexdigest() == digest, "Archive mismatch: " + key)

    if not dest.exists():
        with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            for name, path in sorted(files.items()):
                z.write(path, prefix + name)
            z.writestr(prefix + "SHA256SUMS.txt", manifest)
        verify(pending)
        pending.rename(dest)
    verify(dest)
    digest = sha(dest)
    sidecar = dest.with_suffix(".zip.sha256")
    if sidecar.exists():
        need(sidecar.read_text().split()[0] == digest, "ZIP digest differs")
    else:
        sidecar.write_text(f"{digest}  {dest.name}\n", encoding="ascii")
    return dict(file=dest.name, sha256=digest, verified=len(files), bytes=dest.stat().st_size)


def save(p, pairs, groups, rows):
    stats = analyze(rows)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    files = {"protocol.json": OUT / "protocol.json", "reference/replay.json": REPLAY / "replay.json"}
    max_drift = 0
    for s, arm in QUEUE:
        folder = location(s, arm)
        max_drift = max(max_drift, abs(read(folder / "audit.json")["diagnostic_delta_pp"]))
        for fn in ("best.pt", "train.log", "run.json", "audit.json"):
            files[f"seed{s}/{arm}/{fn}"] = folder / fn
    scripts = ["Diagnostics/diag_l8_ablation.py", "Diagnostics/diag_long_pairs.py",
               "Diagnostics/diag_l8_gap.py", "Diagnostics/diag_l8_replay.py", "Diagnostics/diag_l8_letters.py",
               "Experiments/train_l8_ablation.py", "Tests/test_l8_ablation.py", "LICENSE.txt", ".python-version",
               "Benchmarks/__init__.py", "Experiments/__init__.py", "Diagnostics/__init__.py"]
    for key in [*p["original"]["sources"], *scripts]:
        if not key.startswith("PolarRWKV/") and not key.endswith((".json", ".pt")):
            files["source/" + key] = REPO_ROOT / key
    _atomic_write_json(ANALYSIS / "reference.json", pairs)
    stats["protocol_sha256"] = sha(OUT / "protocol.json")
    _atomic_write_json(ANALYSIS / "paired.json", stats)
    with (ANALYSIS / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0][BASES[0]]))
        writer.writeheader()
        writer.writerows(rows[s][a] for s in SEEDS for a in GROUPS)
    text = render(stats, groups, max_drift)
    (ANALYSIS / REPORT).write_text(text, encoding="utf-8", newline="\n")
    for name in ("metrics.csv", REPORT, "paired.json", "reference.json"):
        files["analysis/" + name] = ANALYSIS / name
    info = archive(files, RESULTS_DIR / "archives")
    _atomic_write_json(OUT / "archive.json", info)
    doc = REPO_ROOT / "Docs" / "Results" / REPORT
    if doc.exists():
        need(doc.read_text(encoding="utf-8") == text, "Existing report differs, kept both copies")
    else:
        doc.write_bytes((ANALYSIS / REPORT).read_bytes())
    print("Verified archive", info, flush=True)
    for a in ARMS:
        print(a, "test-256 pp vs T4 and K4_budget", [stats["contrasts"][a][b][TARGET]["delta"] for b in BASES],
              "saving vs T4", stats["contrasts"][a][BASES[0]]["saving_pct"], flush=True)


def main():
    configure()
    p = plan()
    need(p == read(OUT / "protocol.json"), "Run environment changed")
    _, pairs = baseline()
    streams = load_gutenberg_streams()
    encode = word_features(training_words(streams["train"]))
    groups = {key: masks(streams[name], encode) for key, name in SPLITS.items()}
    rows = reference_rows(pairs, groups)
    audit(p, streams, groups, rows)
    save(p, pairs, groups, rows)


if __name__ == "__main__":
    main()
