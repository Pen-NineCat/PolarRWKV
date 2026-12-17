"""Aggregate cached measurements from the six-author L8 replay."""

import csv
import hashlib
import json
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import REPO_ROOT
from Diagnostics.diag_l8_matched_books import ARM, ARCHIVES, NAME, OUT, SEEDS, score, wkv
from Diagnostics.diag_long_pairs import paired
from Experiments.train_long_pairs import need, read, sha

REPORT = "PolarRWKV7_L8_四档幂码匹配梯度六书复核.md"
GROUPS = (*wkv.ARMS, ARM)


def aggregate(old):
    books = read(OUT / "protocol.json")["books"]
    runs = {s: {} for s in SEEDS}
    rows = []
    for s in SEEDS:
        for a in GROUPS:
            data = read(OUT / f"seed{s}_{a}.json")
            records = data["books"]
            for b in books:
                row = records[b["id"]]
                need(row["all_n"] == b["targets"] == row["inside_n"] + row["other_n"], "Coverage mismatch")
                for field in ("hits", "top5"):
                    need(row["all_" + field] == row["inside_" + field] + row["other_" + field], "Hit mismatch")
                rows.append(dict(seed=s, arm=a, book_id=b["id"], **row))
            values = list(records.values())
            run = runs[s][a] = {"shift_add_per_syn": data["shift_add_per_syn"]}
            for group in ("all", "inside", "other"):
                for field, rank in (("hits", "top1"), ("top5", "top5")):
                    key, n = f"{group}_{field}", f"{group}_n"
                    run[f"macro_{group}_{rank}"] = 100 * mean(r[key] / r[n] for r in values)
                    run[f"micro_{group}_{rank}"] = 100 * sum(r[key] for r in values) / sum(r[n] for r in values)
            run["macro_nll"] = mean(r["nll_sum"] / r["all_n"] for r in values)
            run["micro_nll"] = sum(r["nll_sum"] for r in values) / sum(r["all_n"] for r in values)
            if a in wkv.ARMS:
                need(all(v == old["runs"][str(s)][a][k] for k, v in run.items()), "Reference replay mismatch")
    means = {a: {k: mean(runs[s][a][k] for s in SEEDS) for k in runs[0][a]} for a in GROUPS}
    contrasts = {}
    for a in wkv.ARMS:
        contrasts[a] = {}
        for k in means[a]:
            diff = paired({s: {"T4": runs[s][a][k], "K4_budget": runs[s][ARM][k]} for s in SEEDS})
            contrasts[a][k] = {key: diff[key] for key in ("delta", "delta_by_seed", "paired_sd", "t95", "sign_flip_p")}
    by_book = {}
    for b in books:
        group = [r for r in rows if r["book_id"] == b["id"]]
        need(len(group) == 12 and len({r["inside_n"] for r in group}) == 1, "Word mask mismatch")
        by_book[b["title"]] = {a: {g: 100 * mean(r[g + "_hits"] / r[g + "_n"] for r in group if r["arm"] == a)
                                    for g in ("all", "inside", "other")} for a in GROUPS}
    return dict(runs=runs, means=means, contrasts=contrasts, by_book=by_book, rows=rows)


def render(stats):
    lines = ["# L8 四档幂码匹配梯度六书复核", "",
             "复用 WKV_T4 的六本书和原三组逐书计数。对匹配梯度组三个已冻结检查点逐书评分。"
             "256 窗口、完整块、连续 ASCII 字母的非首字母为词内。先按书等权，再按种子等权。"
             "六本书曾用于 WKV_T4 诊断，本次为同书目比较。移位加沿用原内部验证审计。", "",
             "| 组别 | Top-1 | 词内 | 其他 | 词内 Top-5 | NLL | 每突触移位加 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for a, r in stats["means"].items():
        lines.append(f"| {a} | {r['macro_all_top1']:.4f}% | {r['macro_inside_top1']:.4f}% | "
                     f"{r['macro_other_top1']:.4f}% | {r['macro_inside_top5']:.4f}% | "
                     f"{r['macro_nll']:.6f} | {r['shift_add_per_syn']:.6f} |")
    lines += ["", "## 匹配梯度组减各基线", "", "准确率差按百分点计算。训练种子为重复单位。"
              "t 区间假设三对差值近似正态，双侧精确符号翻转检验最小 p 为 0.25。", "",
              "| 基线 | 指标 | 种子 0 / 1 / 2 | 均差 | 95% t 区间 | 精确 p |",
              "|---|---|---|---:|---|---:|"]
    for a, contrast in stats["contrasts"].items():
        for key, label in (("macro_all_top1", "Top-1"), ("macro_inside_top1", "词内"),
                           ("macro_other_top1", "其他"), ("macro_nll", "NLL"),
                           ("micro_all_top1", "字节加权 Top-1")):
            c = contrast[key]
            values = " / ".join(f"{v:+.5f}" for v in c["delta_by_seed"])
            ci = " / ".join(f"{v:+.5f}" for v in c["t95"]) if c["t95"] else "无变异"
            lines.append(f"| {a} | {label} | {values} | {c['delta']:+.5f} | {ci} | {c['sign_flip_p']:.2f} |")
    lines += ["", "## 逐书 Top-1 差值（百分点）", "",
              "| 书名 | 对 T4 | 对 K4_budget | 对 WKV_T4 | 词内对 T4 | 词内对 WKV_T4 |",
              "|---|---:|---:|---:|---:|---:|"]
    for title, group in stats["by_book"].items():
        diffs = [group[ARM]["all"] - group[a]["all"] for a in wkv.ARMS]
        diffs.extend(group[ARM]["inside"] - group[a]["inside"] for a in ("T4", "WKV_T4"))
        lines.append("| " + title + " | " + " | ".join(f"{d:+.4f}" for d in diffs) + " |")
    lines += ["", "各方案的 f2 档数、校准、正则和时序分支编码存在多处差异。"
              "组间差值衡量整套配置的表现。", "",
              f"本地复核归档为 `Results/archives/{NAME}.zip`。原书、权重与来源归档哈希见 protocol.json。"
              "本地保留来源归档与运行目录时，在 PolarRWKV 根目录执行 "
              "`python -m Diagnostics.diag_l8_matched_report` 复算。"]
    return "\n".join(lines) + "\n"


def save(stats):
    _atomic_write_json(OUT / "paired.json", stats)
    with (OUT / "books.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats["rows"][0]))
        writer.writeheader()
        writer.writerows(stats["rows"])
    report = OUT / REPORT
    report.write_text(render(stats), encoding="utf-8", newline="\n")
    files = {p.name: p for p in OUT.glob("seed*.json")}
    files.update({k: OUT / k for k in ["protocol.json", "books.csv", "paired.json", REPORT]})
    for name in ("diag_l8_matched_books.py", "diag_l8_matched_report.py"):
        files["source/Diagnostics/" + name] = REPO_ROOT / "Diagnostics" / name
    manifest = "".join(f"{sha(p)}  {k}\n" for k, p in sorted(files.items())).encode()
    dest = ARCHIVES / (NAME + ".zip")
    pending = dest.with_suffix(".zip.partial")

    def verify(path):
        with ZipFile(path) as z:
            need(z.testzip() is None and len(z.namelist()) == len(files) + 1, "Corrupt archive")
            need(z.read("SHA256SUMS.txt") == manifest, "Manifest mismatch")
            for k, p in files.items():
                need(hashlib.sha256(z.read(k)).hexdigest() == sha(p), "Mismatch " + k)

    if not dest.exists():
        with ZipFile(pending, "w", compression=ZIP_DEFLATED) as z:
            for k, p in sorted(files.items()):
                z.write(p, k)
            z.writestr("SHA256SUMS.txt", manifest)
        verify(pending)
        pending.rename(dest)
    verify(dest)
    digest = sha(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n", encoding="ascii")
    doc = REPO_ROOT / "Docs" / "Results" / REPORT
    if doc.exists():
        need(doc.read_bytes() == report.read_bytes(), "Existing report differs")
    else:
        doc.write_bytes(report.read_bytes())
    print(dest.name, digest, dest.stat().st_size)


if __name__ == "__main__":
    save(aggregate(score()))
