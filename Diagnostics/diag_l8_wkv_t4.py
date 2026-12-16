"""Score all nine frozen models on the registered books and archive the comparison."""

import csv
import hashlib
import io
import math
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import REPO_ROOT, RESULTS_DIR
from Diagnostics.diag_l8_gap import kind
from Diagnostics.diag_l8_replay import ARCHIVE, NAME as BASE_NAME, replay
from Diagnostics.diag_long_pairs import paired
from Experiments.train_l8_wkv_t4 import (
    ARM, BASES, NAME, OUT, PREDICTIONS, SEEDS, baseline, books, configure, identify, load_run, location,
    plan, restore_model,
)
from Experiments.train_lm_long import build_non_overlapping_blocks, evaluate_blocks, load_gutenberg_streams
from Experiments.train_long_pairs import need, read, sha


REPORT = "PolarRWKV7_L8_WKV_T4_新书目三种子配对.md"
ANALYSIS = OUT / "analysis"
ARMS = (*BASES, ARM)
CONTRASTS = ((BASES[1], BASES[0]), (ARM, BASES[1]), (ARM, BASES[0]))


def book_metrics(model, heldout, device):
    data = replay(model, 256, [heldout], None, False, device)
    rank = data["rank"]
    target_group = kind(data["y"], data["book"]) == 0
    row = {}
    for label, mask in (("all", np.ones(len(rank), dtype=bool)),
                        ("inside", target_group), ("other", ~target_group)):
        selected = rank[mask]
        row[label + "_n"] = int(mask.sum())
        row[label + "_hits"] = int((selected == 1).sum())
        row[label + "_top5"] = int((selected <= 5).sum())
    row["nll_sum"] = float(data["nll"].sum(dtype=np.float64))
    return row


def checkpoint(zip_file, p, pairs, seed, arm):
    stem = f"Results/{BASE_NAME}/seed{seed}/{arm}/"
    path, = (name for name in zip_file.namelist() if name.startswith(stem) and name.endswith(".pt"))
    weights = zip_file.read(path)
    digest = hashlib.sha256(weights).hexdigest()
    need(digest == p["reference_hashes"][str(seed)][arm]["checkpoint"], "Baseline checkpoint changed")
    step, model = restore_model(p["original"]["configs"][arm], seed, io.BytesIO(weights))
    need(step == pairs["rows"][str(seed)][arm]["best_step"], "Baseline selection changed")
    return model


def audit(p, pairs, heldout):
    device = torch.device("cuda")
    data = {}
    streams = load_gutenberg_streams(load_test=False)
    x, y = build_non_overlapping_blocks(streams["internal_val"], 256)
    need(tuple(x.shape) == (4552, 256), "Internal validation windows differ")
    audit_source = sha(Path(__file__))
    protocol_digest = sha(OUT / "protocol.json")
    ANALYSIS.mkdir(exist_ok=True)
    with ZipFile(ARCHIVE) as zip_file:
        for seed in SEEDS:
            data[seed] = {}
            for arm in ARMS:
                ref = None if arm == ARM else pairs["rows"][str(seed)][arm]
                digest = (identify(p, seed)["checkpoint_sha256"] if arm == ARM
                          else p["reference_hashes"][str(seed)][arm]["checkpoint"])
                identity = dict(protocol=protocol_digest, checkpoint=digest, audit_source=audit_source)
                path = ANALYSIS / f"seed{seed}_{arm}.json"
                if path.exists():
                    result = read(path)
                    need(result["identity"] == identity, f"Stale audit {path}")
                else:
                    if ref is None:
                        _, model = load_run(p, seed)
                    else:
                        model = checkpoint(zip_file, p, pairs, seed, arm)
                    model = model.to(device).eval()
                    print(f"New books: {arm} seed {seed}", flush=True)
                    rows = {key: book_metrics(model, (key, text), device) for key, text in heldout}
                    if ref is None:
                        print(f"Full internal validation cost: {arm} seed {seed}", flush=True)
                        val = evaluate_blocks(model, x, y, device, batch_size=32, collect_details=True,
                                              detail_batches=math.ceil(len(x) / 32))
                        need(val["n_tokens"] == 4552 * 256, "Incomplete cost audit")
                        cost = val["graded"]["shift_add_per_syn"]
                    else:
                        val = None
                        cost = ref["shift_add_per_syn"]
                    result = dict(identity=identity, books=rows, shift_add_per_syn=cost, full_validation=val)
                    _atomic_write_json(path, result)
                    del model
                need(0 < result["shift_add_per_syn"] <= 2, "Unexpected cost")
                data[seed][arm] = result
    return data


def summarize(p, data):
    def acc(rows, group, field, macro):
        if macro:
            return 100 * mean(r[group + field] / r[group + "_n"] for r in rows)
        return 100 * sum(r[group + field] for r in rows) / sum(r[group + "_n"] for r in rows)

    runs, by_book = {s: {} for s in SEEDS}, []
    metadata = {b["id"]: b for b in p["books"]}
    for seed in SEEDS:
        for arm in ARMS:
            entry = data[seed][arm]
            need(entry["books"].keys() == metadata.keys(), "Unexpected books")
            for key, row in entry["books"].items():
                need(row["all_n"] == metadata[key]["targets"] == row["inside_n"] + row["other_n"],
                     "Unexpected score coverage")
                need(row["all_hits"] == row["inside_hits"] + row["other_hits"], "Top-1 counts differ")
                need(row["all_top5"] == row["inside_top5"] + row["other_top5"], "Top-5 counts differ")
                need(0 < row["nll_sum"] < 20 * row["all_n"], "Unexpected NLL")
                for group in ("inside", "other"):
                    need(0 <= row[group + "_hits"] <= row[group + "_top5"] <= row[group + "_n"],
                         "Unexpected accuracy")
                by_book.append(dict(seed=seed, arm=arm, book_id=key, **row))
            rows = list(entry["books"].values())
            summary = {"shift_add_per_syn": entry["shift_add_per_syn"]}
            for group in ("all", "inside", "other"):
                for rank, field in (("top1", "_hits"), ("top5", "_top5")):
                    for averaging in ("macro", "micro"):
                        summary[f"{averaging}_{group}_{rank}"] = acc(rows, group, field, averaging == "macro")
            for averaging in ("macro", "micro"):
                summary[f"{averaging}_inside_minus_other"] = (summary[f"{averaging}_inside_top1"]
                                                               - summary[f"{averaging}_other_top1"])
            summary["macro_nll"] = mean(r["nll_sum"] / r["all_n"] for r in rows)
            summary["micro_nll"] = sum(r["nll_sum"] for r in rows) / sum(r["all_n"] for r in rows)
            runs[seed][arm] = summary

    means = {a: {k: mean(runs[s][a][k] for s in SEEDS) for k in runs[0][a]} for a in ARMS}
    comparisons = {}
    ref, test = BASES
    for arm, base in CONTRASTS:
        result = {}
        for key in means[arm]:
            stats = paired({s: {ref: runs[s][base][key], test: runs[s][arm][key]} for s in SEEDS})
            result[key] = {k: v for k, v in stats.items() if k not in (*BASES, "delta_seeds12")}
        comparisons[f"{arm}-{base}"] = result
    c_t4, c_budget, c_mix = [means[a]["shift_add_per_syn"] for a in ARMS]
    cost = dict(saving_vs_T4_pct=100 * (1 - c_mix / c_t4),
                cost_vs_K4_budget_pct=100 * (c_mix / c_budget - 1),
                retained_pct=100 * (c_t4 - c_mix) / (c_t4 - c_budget))
    macro = comparisons[f"{ARM}-{test}"]
    comparisons_for_prediction = [macro[k] for k in ("macro_inside_top1", "macro_inside_minus_other")]
    if all(min(x["delta_by_seed"]) > 0 for x in comparisons_for_prediction):
        directional = "两项差值在三个种子上都为正"
    elif all(x["delta"] > 0 for x in comparisons_for_prediction):
        directional = "两项均差为正，种子间有分歧"
    else:
        directional = "至少一项均差未达到预设的正方向"
    gap = means[ref]["macro_inside_top1"] - means[test]["macro_inside_top1"]
    recovered = 100 * macro["macro_inside_top1"]["delta"] / gap if gap > 0 else None
    return dict(means=means, runs=runs, comparisons=comparisons, by_book=by_book, cost=cost,
                decision=dict(direction=directional, reference_gap_pp=gap, recovered_pct=recovered,
                              cost_prediction_met=c_budget < c_mix < c_t4 and cost["retained_pct"] > 50))


def render(p, stats):
    means, comparisons, cost, decision = (stats[k] for k in ("means", "comparisons", "cost", "decision"))
    lines = ["# L8 WKV_T4 新书目三种子配对", "",
             "种子 0、1、2 各训练一次 WKV_T4，复用 T4 和 K4_budget 的六个检查点。"
             "WKV_T4 从 K4_budget 恢复 in、v、o 的 T4 配置。每个模型按原内部验证选点。",
             f"[实验前的预测与判定规则]({PREDICTIONS.name})", "",
             "## 六本书等权均值", "",
             "| 组别 | 256 Top-1 | 词内 Top-1 | 其他 Top-1 | 词内 Top-5 | 256 NLL | 每突触移位加 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        r = means[a]
        lines.append(f"| {a} | {r['macro_all_top1']:.4f}% | {r['macro_inside_top1']:.4f}% | "
                     f"{r['macro_other_top1']:.4f}% | {r['macro_inside_top5']:.4f}% | "
                     f"{r['macro_nll']:.6f} | {r['shift_add_per_syn']:.6f} |")
    lines += ["", "## 配对差值", "",
              "准确率差值用百分点。每个种子先对六本书等权，再做同种子对比。t 区间以配对差近似正态为前提。",
              "", "| 对比 | 指标 | 种子 0 / 1 / 2 | 均差 | 95% t 区间 | 精确 p |",
              "|---|---|---|---:|---|---:|"]
    for a, b in CONTRASTS:
        r = comparisons[f"{a}-{b}"]
        for key, label in (("macro_all_top1", "全部"), ("macro_inside_top1", "词内"),
                           ("macro_other_top1", "其他"), ("macro_inside_minus_other", "词内差值减其他差值"),
                           ("macro_inside_top5", "词内 Top-5")):
            c = r[key]
            seeds = " / ".join(f"{x:+.4f}" for x in c["delta_by_seed"])
            ci = " / ".join(f"{x:+.4f}" for x in c["t95"]) if c["t95"] else "无变异"
            lines.append(f"| {a} − {b} | {label} | {seeds} | {c['delta']:+.4f} | {ci} | {c['sign_flip_p']:.2f} |")
    lines += ["", f"按预定规则，词内提升及其相对其他位置的优势表现为「{decision['direction']}」。"]
    gap = decision["reference_gap_pp"]
    if gap > 0:
        lines.append(f"K4_budget 比 T4 的词内 Top-1 低 {gap:.4f} 个百分点。WKV_T4 恢复比例为 "
                     f"{decision['recovered_pct']:.1f}%。")
    else:
        lines.append(f"T4 减 K4_budget 的词内均差为 {gap:+.4f} 个百分点，恢复比例的分母未达到正值。")
    c = comparisons[f"{ARM}-{BASES[1]}"]
    lines += [f"按全部目标字节汇总，WKV_T4 对 K4_budget 的词内 Top-1 均差为 "
              f"{c['micro_inside_top1']['delta']:+.4f}，其他位置为 {c['micro_other_top1']['delta']:+.4f} 个百分点。",
              "统计重复单位为种子。三对种子的双侧精确符号翻转检验最小 p 值为 0.25。", "",
              "## 逐书差值", "",
              "| 作者与书名 | 目标字节 | 词内字节 | WKV_T4 − K4_budget 词内 | 其他 |",
              "|---|---:|---:|---:|---:|"]
    per_book = {(r["book_id"], r["seed"], r["arm"]): r for r in stats["by_book"]}
    for book in p["books"]:
        key = book["id"]
        avg = []
        row = per_book[key, 0, ARM]
        for group in ("inside", "other"):
            avg.append(100 * mean((per_book[key, s, ARM][group + "_hits"] -
                                   per_book[key, s, BASES[1]][group + "_hits"]) /
                                  per_book[key, s, ARM][group + "_n"] for s in SEEDS))
        lines.append(f"| {book['author']} · {book['title']} | {book['targets']:,} | {row['inside_n']:,} | "
                     f"{avg[0]:+.4f} | {avg[1]:+.4f} |")
    lines += ["", "## 移位加开销", "",
              f"WKV_T4 比 T4 节省 **{cost['saving_vs_T4_pct']:.2f}%**，相对 K4_budget 的开销变化为 "
              f"**{cost['cost_vs_K4_budget_pct']:+.2f}%**，保留了 K4_budget 原节省量的 "
              f"**{cost['retained_pct']:.2f}%**。移位加预测{'符合' if decision['cost_prediction_met'] else '未符合'}预设。",
              "三种配置均采用相同的 4,552 个内部验证窗估算，表中该列是每突触移位加均值。", "",
              f"本地归档为 `Results/archives/{NAME}.zip`。含冻结协议、预测、九个检查点的核验记录、三个新权重、"
              "原始书目、训练与评估源码、逐书计数、配对统计和 SHA-256 清单。旧权重保存在原双基线 ZIP。"]
    return "\n".join(lines) + "\n"


def finish(p, data, pairs):
    stats = summarize(p, data)
    stats["protocol_sha256"] = sha(OUT / "protocol.json")
    _atomic_write_json(ANALYSIS / "paired.json", stats)
    _atomic_write_json(ANALYSIS / "baseline.json", pairs)
    with (ANALYSIS / "books.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats["by_book"][0]))
        writer.writeheader()
        writer.writerows(stats["by_book"])
    report = ANALYSIS / REPORT
    report.write_text(render(p, stats), encoding="utf-8", newline="\n")
    files = [OUT / "protocol.json", report,
             *(ANALYSIS / name for name in ("paired.json", "baseline.json", "books.csv")),
             *(ANALYSIS / f"seed{s}_{a}.json" for s in SEEDS for a in ARMS),
             *(OUT / "books" / f"pg{b['id']}.txt" for b in p["books"])]
    for seed in SEEDS:
        files.extend(location(seed) / name for name in ("run.json", "train.log", "best.pt"))
    sources = {"Experiments/train_l8_wkv_t4.py", "Experiments/train_l8_ablation.py",
               "Diagnostics/diag_l8_wkv_t4.py", "Diagnostics/diag_l8_replay.py", "Diagnostics/diag_l8_gap.py",
               "Diagnostics/diag_long_pairs.py", "Tests/test_l8_wkv_t4.py", PREDICTIONS.relative_to(REPO_ROOT).as_posix()}
    sources.update(k for k in p["original"]["sources"]
                   if not k.startswith("PolarRWKV/") and (REPO_ROOT / k).is_file())
    archive_files = {f"source/{s}": REPO_ROOT / s for s in sources}
    archive_files.update({f.relative_to(OUT).as_posix(): f for f in files})
    sums = {key: sha(path) for key, path in sorted(archive_files.items())}
    manifest = "".join(f"{v}  {k}\n" for k, v in sums.items()).encode()
    directory = RESULTS_DIR / "archives"
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / (NAME + ".zip")
    pending = dest.with_suffix(".zip.partial")
    prefix = f"Results/{NAME}/"

    def verify(path):
        with ZipFile(path) as z:
            need(len(z.namelist()) == len(sums) + 1 and z.read(prefix + "SHA256SUMS.txt") == manifest,
                 "Archive manifest differs")
            for key, digest in sums.items():
                need(hashlib.sha256(z.read(prefix + key)).hexdigest() == digest, f"Archive differs: {key}")

    if not dest.exists():
        with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            for key, path in sorted(archive_files.items()):
                z.write(path, prefix + key)
            z.writestr(prefix + "SHA256SUMS.txt", manifest)
        verify(pending)
        pending.rename(dest)
    verify(dest)
    digest = sha(dest)
    sidecar = dest.with_suffix(".zip.sha256")
    if sidecar.exists():
        need(sidecar.read_text(encoding="ascii").split()[0] == digest, "Unexpected ZIP SHA-256")
    else:
        sidecar.write_text(f"{digest}  {dest.name}\n", encoding="ascii")
    info = dict(file=dest.name, sha256=digest, bytes=dest.stat().st_size, verified=len(sums))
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
    need(p == read(OUT / "protocol.json"), "Protocol or book bytes changed")
    _, pairs = baseline()
    heldout, _ = books()
    for seed in SEEDS:
        identify(p, seed)
    finish(p, audit(p, pairs, heldout), pairs)


if __name__ == "__main__":
    main()
