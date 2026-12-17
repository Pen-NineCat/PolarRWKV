"""Matched temporal T4 intervention on E1 and the six-author panel."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import REPO_ROOT
from Diagnostics.diag_long_pairs import flatten, paired
from Experiments.train_l8_matched_wkv import (
    ARM, NAME, OUT, ROOT, SEEDS, base, load_run, need, plan, previous, read, sha,
)

REPORT = "PolarRWKV7_L8_匹配梯度下时序分支T4三种子复核.md"
ANALYSIS = ROOT / "analysis"
REF = base.GRAD
COST = "shift_add_per_syn"
ACC = "test_ctx_acc_pct"
NLL = "test_ctx_nll"


def references():
    with ZipFile(base.ARCHIVES / (previous.NAME + ".zip")) as z:
        authors = json.loads(z.read("paired.json"))
    with ZipFile(base.ARCHIVES / (base.NAME + ".zip")) as z:
        original = json.loads(z.read(f"Results/{base.NAME}/analysis/paired.json"))
    return authors, original


def audit(p, authors, original):
    docs, _ = previous.wkv.books()
    streams = base.trainer.load_gutenberg_streams()
    x, y = base.trainer.build_non_overlapping_blocks(streams["internal_val"], 256)
    need(tuple(x.shape) == (4552, 256), "Validation set changed")
    device = torch.device("cuda")
    rows = [row for row in authors["rows"] if row["arm"] == REF]
    pairs = {}
    ANALYSIS.mkdir(exist_ok=True)
    baseline_plan = base.plan()
    for s in SEEDS:
        pairs[s] = {}
        for a in (REF, ARM):
            if a == REF:
                info, model = base.load_run(baseline_plan, a, s)
                need(info["checkpoint"] == read(previous.OUT / f"seed{s}_{a}.json")["identity"]["checkpoint"],
                     "Different reference model")
            else:
                info, model = load_run(p, s)
            identity = dict(checkpoint=info["checkpoint"], protocol=sha(OUT / "protocol.json"),
                            source=sha(Path(__file__)))
            path = ANALYSIS / f"seed{s}_{a}.json"
            if path.exists():
                doc = read(path)
                need(doc["identity"] == identity, "Stale diagnostics")
            else:
                print(f"Replay E1 seed {s} {a}", flush=True)
                model.to(device).eval()
                record = info["record"]
                replay = previous.wkv.replay(model, 256, streams["heldout_test"], None, False, device)
                inside = previous.wkv.kind(replay["y"], replay["book"]) == 0
                hit = replay["rank"] == 1
                need(abs(hit.mean() - record["test_ctx"]["acc"]) < 1e-10, "E1 Top-1 mismatch")
                need(abs(replay["nll"].mean(dtype="float64") - record["test_ctx"]["nll"]) < 1e-6, "E1 NLL mismatch")
                book_rows = []
                cost = None
                if a == ARM:
                    for key, stream in docs:
                        metrics = previous.wkv.book_metrics(model, (key, stream), device)
                        book_rows.append(dict(seed=s, arm=a, book_id=key, **metrics))
                        print(f"Scored seed {s}, book {key}", flush=True)
                    print(f"Full validation cost seed {s}", flush=True)
                    cost = base.trainer.evaluate_blocks(model, x, y, device, batch_size=32, collect_details=True,
                                                        detail_batches=math.ceil(len(x) / 32))
                    row = flatten(a, s, record, cost)
                else:
                    row = dict(original["rows"][str(s)][a])
                    need(row[ACC] == 100 * record["test_ctx"]["acc"], "Reference row mismatch")
                row.update(e1_inside=100 * float(hit[inside].mean()), e1_other=100 * float(hit[~inside].mean()),
                           e1_inside_top5=100 * float((replay["rank"][inside] <= 5).mean()))
                doc = dict(identity=identity, row=row, books=book_rows, audit=cost)
                _atomic_write_json(path, doc)
            rows.extend(doc["books"])
            pairs[s][a] = doc["row"]
            del model
    return rows, pairs


def summarize(rows, pairs, metadata):
    lookup = {(r["seed"], r["arm"], r["book_id"]): r for r in rows}
    need(len(lookup) == len(rows) == 36, "Incomplete panel")
    for book in metadata:
        key = book["id"]
        records = [lookup[s, a, key] for s in SEEDS for a in (REF, ARM)]
        need(len({r["inside_n"] for r in records}) == 1, "Word masks differ")
        for r in records:
            need(r["all_n"] == book["targets"] == r["inside_n"] + r["other_n"], "Coverage changed")
            for suffix in ("hits", "top5"):
                need(r["all_" + suffix] == r["inside_" + suffix] + r["other_" + suffix], "Invalid counts")
    for s in SEEDS:
        for a in (REF, ARM):
            r = pairs[s][a]
            panel = [lookup[s, a, b["id"]] for b in metadata]
            for g in ("all", "inside", "other"):
                for field in ("hits", "top5"):
                    r[f"books_{g}_{field}"] = 100 * mean(d[g + "_" + field] / d[g + "_n"] for d in panel)
            r["books_nll"] = mean(d["nll_sum"] / d["all_n"] for d in panel)
            r["micro_acc"] = 100 * sum(d["all_hits"] for d in panel) / sum(d["all_n"] for d in panel)
            r["books_priority"] = r["books_inside_hits"] - r["books_other_hits"]
            r["e1_priority"] = r["e1_inside"] - r["e1_other"]
    stats = {}
    for key in sorted(set(pairs[0][REF]) - {"seed", "arm", "best_step"}):
        c = paired({s: {"T4": pairs[s][REF][key], "K4_budget": pairs[s][ARM][key]} for s in SEEDS})
        stats[key] = {k: c[k] for k in ("delta", "delta_by_seed", "paired_sd", "t95", "sign_flip_p")}
        stats[key].update({REF: c["T4"], ARM: c["K4_budget"]})
    per_book = {}
    for book in metadata:
        key = book["id"]
        per_book[book["title"]] = {
            g: mean(100 * (lookup[s, ARM, key][g + "_hits"] - lookup[s, REF, key][g + "_hits"])
                    / lookup[s, REF, key][g + "_n"] for s in SEEDS) for g in ("all", "inside", "other")}
    return dict(metrics=stats, runs=pairs, by_book=per_book, rows=rows, protocol=sha(OUT / "protocol.json"))


def render(result, authors, original):
    metrics = result["metrics"]
    lines = ["# L8 四档幂码匹配梯度下的时序分支 T4 三种子配对", "",
             "实验组 matched_wkv_t4 在 payload_matched 上仅将八层 in、v、o 恢复为 T4 的有符号四档线性值和对应跳幅梯度。"
             "E、f1、D 保留四档幂码，f2 为 1、4、8、16，r、k 为四步二值。逐档正则目标均为 0.20。"
             "三个种子的原 T4 初始化校准参数哈希分别与基线一致，均按 5,000 步内的内部验证最低 NLL 选点。", "",
             "## 同种子配对", "",
             "差值为实验组减基线。准确率为百分比，差值为百分点。E1 用原测试协议，六书按书等权。"
             "词内为连续 ASCII 字母的非首字母。优先恢复量为词内差值减其他位置差值。", "",
             "| 指标 | 基线 | 实验组 | 种子 0 / 1 / 2 差值 | 均差 | 95% t 区间 | 双侧精确 p |",
             "|---|---:|---:|---|---:|---|---:|"]
    for key, label in ((ACC, "E1 256 Top-1"), (NLL, "E1 256 NLL"), ("e1_inside", "E1 词内"),
                       ("e1_other", "E1 其他"), ("e1_priority", "E1 词内与其他之差"),
                       ("e1_inside_top5", "E1 词内 Top-5"), ("test_e1_64_acc_pct", "E1 64 Top-1"),
                       ("test_stream_4096_acc_pct", "E1 4K Top-1"), ("books_all_hits", "六书 256 Top-1"),
                       ("books_nll", "六书 NLL"), ("books_inside_hits", "六书词内"),
                       ("books_other_hits", "六书其他"), ("books_priority", "六书词内与其他之差"),
                       ("books_inside_top5", "六书词内 Top-5"), ("micro_acc", "六书按字节加权 Top-1"),
                       ("active_frac", "内部验证非零比例"), (COST, "内部验证每突触移位加")):
        c = metrics[key]
        seeds = " / ".join(f"{v:+.5f}" for v in c["delta_by_seed"])
        ci = " / ".join(f"{v:+.5f}" for v in c["t95"]) if c["t95"] else "无变异"
        lines.append(f"| {label} | {c[REF]:.6f} | {c[ARM]:.6f} | {seeds} | {c['delta']:+.6f} | {ci} | "
                     f"{c['sign_flip_p']:.2f} |")
    lines += ["", "## 逐书 Top-1 配对差值（百分点）", "",
              "| 书目 | 全部 | 词内 | 其他 |", "|---|---:|---:|---:|"]
    for title, d in result["by_book"].items():
        lines.append(f"| {title} | {d['all']:+.4f} | {d['inside']:+.4f} | {d['other']:+.4f} |")
    lines += ["", "## 与既有方案比较", "",
              "| 方案 | E1 256 Top-1 | 六书 Top-1 | 六书 NLL | 比 T4 节省移位加 |",
              "|---|---:|---:|---:|---:|"]
    for a in (*previous.wkv.ARMS, REF, ARM):
        if a == ARM:
            acc, nll, cost = [metrics[k][a] for k in ("books_all_hits", "books_nll", COST)]
        else:
            acc, nll, cost = [authors["means"][a][k] for k in ("macro_all_top1", "macro_nll", COST)]
        e1 = f"{metrics[ACC][a]:.4f}%" if a == ARM else (
            f"{original['means'][a][ACC]:.4f}%" if a in original["means"] else "未评估")
        lines.append(f"| {a} | {e1} | {acc:.4f}% | {nll:.6f} | {100*(1-cost/original['means']['T4'][COST]):.2f}% |")
    lines += ["", "旧 WKV_T4 使用 K4_budget 的 E、D、FFN 设置，包含五档 f2 和分位点首档正则。"
              "本次主对照固定四档幂码及逐档训练规则。算术估算来自 4,552 个内部验证窗。"
              "两组评估书目都曾参与诊断。种子是统计重复单位，三对双侧精确符号翻转检验最小 p 为 0.25。"
              "t 区间依赖配对差近似正态。", "",
              f"本地归档 `Results/archives/{NAME}.zip`。复核时保留来源实验目录，"
              "从 PolarRWKV 根目录运行 `python -m Experiments.train_l8_matched_wkv`。"]
    return "\n".join(lines) + "\n"


def save(p, result, authors, original):
    _atomic_write_json(ANALYSIS / "paired.json", result)
    report = ANALYSIS / REPORT
    report.write_text(render(result, authors, original), encoding="utf-8", newline="\n")
    with (ANALYSIS / "books.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    paths = [OUT / "protocol.json", report, ANALYSIS / "paired.json", ANALYSIS / "books.csv"]
    for s in SEEDS:
        paths.extend(OUT / f"seed{s}" / ARM / f for f in ("best.pt", "run.json", "train.log"))
        paths.extend(ANALYSIS / f"seed{s}_{a}.json" for a in (REF, ARM))
    files = {f.relative_to(ROOT).as_posix(): f for f in paths}
    sources = {"Experiments/train_l8_matched_wkv.py", "Diagnostics/diag_l8_matched_wkv.py",
               "Experiments/train_l8_payload_mechanisms.py", "Experiments/train_l8_payload_only.py",
               "Experiments/train_l8_ablation.py", "Experiments/train_l8_wkv_t4.py", "Diagnostics/diag_l8_wkv_t4.py",
               "Diagnostics/diag_l8_matched_books.py", "Diagnostics/diag_l8_replay.py", "Diagnostics/diag_l8_gap.py",
               "Diagnostics/diag_long_pairs.py"}
    sources.update(k for k in p["original"]["sources"] if not k.startswith("PolarRWKV/") and (REPO_ROOT / k).is_file())
    files.update({f"source/{k}": REPO_ROOT / k for k in sources})
    manifest = "".join(f"{sha(v)}  {k}\n" for k, v in sorted(files.items())).encode()
    dest = base.ARCHIVES / (NAME + ".zip")
    tmp = dest.with_suffix(".zip.partial")

    def verify(path):
        with ZipFile(path) as z:
            need(len(z.namelist()) == len(files)+1 and z.read("SHA256SUMS.txt") == manifest, "Manifest mismatch")
            for k, v in files.items():
                need(hashlib.sha256(z.read(k)).hexdigest() == sha(v), k)

    if not dest.exists():
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            for k, v in files.items():
                z.write(v, k)
            z.writestr("SHA256SUMS.txt", manifest)
        verify(tmp)
        tmp.rename(dest)
    verify(dest)
    digest = sha(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n", encoding="ascii")
    doc = REPO_ROOT / "Docs/Results" / REPORT
    if doc.exists():
        need(doc.read_bytes() == report.read_bytes(), "Report changed")
    else:
        doc.write_bytes(report.read_bytes())
    print("Verified", dest.name, digest, dest.stat().st_size)


def main():
    base.configure()
    p = plan()
    need(p == read(OUT / "protocol.json"), "Protocol changed")
    authors, original = references()
    rows, pairs = audit(p, authors, original)
    save(p, summarize(rows, pairs, p["books"]), authors, original)


if __name__ == "__main__":
    main()
