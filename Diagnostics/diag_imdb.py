"""Post-hoc IMDb v1.0 error-mode & ceiling diagnosis for PolarRWKV-7 checkpoints.

Strictly read-only on ``PolarEncoder/data/aclImdb_v1.tar.gz`` and saved validation
checkpoints; stays entirely on the internal ``fit`` (22,500) / ``internal_val`` (2,500)
split without touching held-out test text.

Decomposes validation errors across five quantitative axes:
  1. Same-split linear NBSVM baselines (20k 1-gram L<=256 vs full 1-2gram L<=256 vs full length).
  2. Logit bias skew & temperature-scaled NLL calibration per checkpoint.
  3. Cross-model agreement, softmax ensemble, and consensus-error rate.
  4. Original IMDb star-rating breakdown (1..4 vs 7..10), OOV/UNK fraction, and review length.
  5. Generalization gap (fit subset vs val) and top high-confidence consensus disagreements.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import sys
import tarfile
import time

import torch
from torch.nn import functional as F

from Benchmarks.Paths import RESULTS_DIR
from Experiments.train_imdb import (
    DEFAULT_ARCHIVE,
    MIN_FREQ,
    UNK_ID,
    IMDbData,
    IMDbSplit,
    _MEMBER_RE,
    load_imdb_data,
    tokenize_review,
)
from PolarRWKV.v1.model import PolarRWKV7Classifier


def default_checkpoints() -> list[tuple[str, Path, int, int, int]]:
    res = RESULTS_DIR
    return [
        ("L6_d256_T4_sq_goose", res / "rwkv7-imdb-wide-d256/checkpoints/seed0_rwkv7_L6_d256_T4_sq_goose.pt", 256, 4, 512),
        ("L6_d128_T4_sq_goose", res / "rwkv7-imdb-depth-4arm/checkpoints/seed0_rwkv7_L6_T4_sq_goose.pt", 128, 4, 256),
        ("L6_d128_cont_goose", res / "rwkv7-imdb-depth-4arm/checkpoints/seed0_rwkv7_L6_cont_goose.pt", 128, 4, 256),
        ("L2_d128_T4_sq", res / "rwkv7-imdb-depth-4arm/checkpoints/seed0_rwkv7_L2_T4_sq.pt", 128, 4, 256),
    ]


def load_raw_fit_val(
    archive_path: Path = DEFAULT_ARCHIVE,
    *,
    split_seed: int = 202602,
    val_per_class: int = 1250,
) -> tuple[list[tuple[list[str], int, int, str]], list[tuple[list[str], int, int, str]]]:
    """Reproduce ``load_imdb_data`` fit/val ordering with original star ratings & raw texts."""
    train_items: list[tuple[int, int, int, list[str], str]] = []
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            m = _MEMBER_RE.match(member.name)
            if not m:
                continue
            split_name, pol, doc_idx_s, rating_s = m.groups()
            if split_name != "train":
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            text = fobj.read().decode("utf-8", errors="replace")
            toks = tokenize_review(text)
            label = 1 if pol == "pos" else 0
            train_items.append((label, int(doc_idx_s), int(rating_s), toks, text))

    train_items.sort(key=lambda r: (r[0], r[1]))
    rng = random.Random(split_seed)
    fit_rows: list[tuple[list[str], int, int, str]] = []
    val_rows: list[tuple[list[str], int, int, str]] = []
    for cls in (0, 1):
        cls_rows = [(toks, lbl, rating, text) for lbl, _, rating, toks, text in train_items if lbl == cls]
        rng.shuffle(cls_rows)
        val_rows.extend(cls_rows[:val_per_class])
        fit_rows.extend(cls_rows[val_per_class:])
    rng.shuffle(fit_rows)
    rng.shuffle(val_rows)
    return fit_rows, val_rows


def fit_eval_nbsvm(
    fit_rows: list[tuple[list[str], int, int, str]],
    val_rows: list[tuple[list[str], int, int, str]],
    *,
    max_len: int | None = None,
    use_bigrams: bool = True,
    max_vocab: int | None = None,
) -> tuple[float, float, torch.Tensor, int]:
    """Naive Bayes log-count ratio + L2-regularized logistic regression via ``F.embedding_bag``."""

    def extract_feats(toks: list[str]) -> set[str]:
        t = toks[:max_len] if max_len is not None else toks
        feats = set(t)
        if use_bigrams:
            for i in range(len(t) - 1):
                feats.add(t[i] + "\t" + t[i + 1])
        return feats

    df: Counter[str] = Counter()
    p_cnt: Counter[str] = Counter()
    q_cnt: Counter[str] = Counter()
    fit_feats: list[set[str]] = []
    fit_y: list[int] = []
    for toks, y, _, _ in fit_rows:
        fs = extract_feats(toks)
        fit_feats.append(fs)
        fit_y.append(y)
        df.update(fs)
        if y == 1:
            p_cnt.update(fs)
        else:
            q_cnt.update(fs)

    min_df = 2 if use_bigrams else MIN_FREQ
    if max_vocab is not None:
        kept = [f for f, c in df.most_common(max_vocab) if c >= min_df]
    else:
        kept = [f for f, c in df.items() if c >= min_df]
    f2i = {f: i for i, f in enumerate(kept)}
    vocab_n = len(kept)

    p_tot = sum(p_cnt[f] for f in kept) + vocab_n
    q_tot = sum(q_cnt[f] for f in kept) + vocab_n
    r = torch.zeros(vocab_n, dtype=torch.float32)
    for f, i in f2i.items():
        r[i] = math.log((p_cnt[f] + 1.0) / p_tot) - math.log((q_cnt[f] + 1.0) / q_tot)

    def build_bag(rows_feats: list[set[str]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids_list: list[int] = []
        offsets: list[int] = []
        weights: list[float] = []
        off = 0
        for fs in rows_feats:
            offsets.append(off)
            for f in fs:
                ci = f2i.get(f)
                if ci is not None:
                    ids_list.append(ci)
                    weights.append(float(r[ci]))
            off = len(ids_list)
        return (
            torch.tensor(ids_list, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long),
            torch.tensor(weights, dtype=torch.float32),
        )

    tr_ids, tr_off, tr_w = build_bag(fit_feats)
    y_tr = torch.tensor(fit_y, dtype=torch.float32)
    val_feats = [extract_feats(toks) for toks, _, _, _ in val_rows]
    va_ids, va_off, va_w = build_bag(val_feats)
    y_va = torch.tensor([y for _, y, _, _ in val_rows], dtype=torch.float32)

    best_acc, best_nll, best_probs = -1.0, 99.0, torch.zeros_like(y_va)
    for lam in (1.0, 5.0, 20.0):
        w = torch.zeros((vocab_n, 1), requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.2)
        for _ in range(35):
            opt.zero_grad()
            logits = F.embedding_bag(tr_ids, w, tr_off, mode="sum", per_sample_weights=tr_w).squeeze(1) + b
            loss = F.binary_cross_entropy_with_logits(logits, y_tr) + 0.5 * lam * (w * w).sum() / len(y_tr)
            loss.backward()
            opt.step()
        with torch.no_grad():
            va_logits = F.embedding_bag(va_ids, w, va_off, mode="sum", per_sample_weights=va_w).squeeze(1) + b
            va_probs = torch.sigmoid(va_logits)
            va_acc = float(((va_probs >= 0.5).float() == y_va).float().mean())
            va_nll = float(F.binary_cross_entropy_with_logits(va_logits, y_va))
            if va_acc > best_acc or (va_acc == best_acc and va_nll < best_nll):
                best_acc, best_nll, best_probs = va_acc, va_nll, va_probs.clone()
    return best_acc, best_nll, best_probs, vocab_n


@torch.no_grad()
def eval_ckpt_logits(
    ckpt_path: Path,
    data: IMDbData,
    split: IMDbSplit,
    *,
    width: int,
    heads: int,
    ff_width: int,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = PolarRWKV7Classifier(
        vocab_size=data.vocab_size,
        num_classes=2,
        num_segments=0,
        n_layers=int(cfg["n_layers"]),
        width=width,
        heads=heads,
        ff_width=ff_width,
        mode=cfg["mode"],
        r_mode=cfg.get("r_mode"),
        k_mode=cfg.get("k_mode"),
        v_mode=cfg.get("v_mode"),
        o_mode=cfg.get("o_mode"),
        in_mode=cfg.get("in_mode"),
        e_mode=cfg.get("e_mode"),
        f1_mode=cfg.get("f1_mode"),
        f2_mode=cfg.get("f2_mode"),
        deep_mode=cfg.get("deep_mode"),
        embed_mode=cfg["embed_mode"],
        surrogate=cfg.get("surrogate", "mode_matched"),
        use_delta=cfg.get("use_delta", True),
        default_steps=cfg.get("default_steps", 4),
        use_v_first=cfg.get("use_v_first", False),
        use_out_gate=cfg.get("use_out_gate", False),
        depth_scaled_init=cfg.get("depth_scaled_init", True),
        dropout=0.20,
        pair_mode=False,
        seed=int(ck["seed"]),
    ).to(device)
    model.load_state_dict({k: v.to(device) for k, v in ck["best_model"].items()})
    model.eval()
    logits_all: list[torch.Tensor] = []
    n = len(split.labels)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        tok = split.tokens[s:e].to(device)
        vm = split.valid_mask[s:e].to(device)
        max_l = max(1, int(vm.sum(dim=1).max().item()))
        lg, _ = model(tok[:, :max_l], vm[:, :max_l], details=False)
        logits_all.append(lg.cpu())
    return torch.cat(logits_all, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="IMDb v1.0 error-mode & ceiling diagnosis for PolarRWKV-7")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--device", default="cpu", help="Device for checkpoint inference (default: cpu)")
    parser.add_argument("--threads", type=int, default=6, help="CPU thread limit when running on CPU")
    parser.add_argument("--fit-sub-rows", type=int, default=1000, help="Fit subset rows for generalization gap check")
    parser.add_argument("--top-examples", type=int, default=8, help="Number of consensus error snippets to print")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save structured metrics JSON")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    t0 = time.perf_counter()
    data = load_imdb_data(archive_path=args.archive, load_test=True)
    fit_rows, val_rows = load_raw_fit_val(archive_path=args.archive)

    val_labels = torch.tensor([y for _, y, _, _ in val_rows], dtype=torch.int64)
    val_orig_len = torch.tensor([len(toks) for toks, _, _, _ in val_rows], dtype=torch.int64)
    if not torch.equal(val_labels, data.internal_val.labels):
        raise RuntimeError("Label alignment mismatch against cached IMDb split")
    if not torch.equal(val_orig_len, data.internal_val.orig_len):
        raise RuntimeError("Length alignment mismatch against cached IMDb split")
    val_ratings = torch.tensor([r for _, _, r, _ in val_rows], dtype=torch.int64)
    print(f"Alignment verified cleanly ({time.perf_counter() - t0:.1f}s). n_val={len(val_rows)}", flush=True)

    report: dict = {"n_val": len(val_rows), "nbsvm": {}, "models": {}, "stars": {}, "slices": {}, "gen_gap": {}}

    # 1. NBSVM baselines
    print("\n=== 1. Linear NBSVM Baselines (Exact Same 22.5k fit / 2.5k val) ===", flush=True)
    nb_results: dict[str, tuple[float, float, torch.Tensor]] = {}
    for label, kw in [
        ("NBSVM_1g_L256_V20k", {"max_len": 256, "use_bigrams": False, "max_vocab": 20000}),
        ("NBSVM_1-2g_L256_FullV", {"max_len": 256, "use_bigrams": True, "max_vocab": None}),
        ("NBSVM_1-2g_FullLen_FullV", {"max_len": None, "use_bigrams": True, "max_vocab": None}),
    ]:
        acc, nll, probs, n_feats = fit_eval_nbsvm(fit_rows, val_rows, **kw)
        nb_results[label] = (acc, nll, probs)
        report["nbsvm"][label] = {"acc": acc, "nll": nll, "n_feats": n_feats}
        print(f"  {label:<26}: acc={acc * 100:.2f}%, nll={nll:.4f}, n_feats={n_feats}", flush=True)

    # 2. Evaluate available neural checkpoints
    ckpts = [c for c in default_checkpoints() if c[1].is_file()]
    if not ckpts:
        raise FileNotFoundError("No IMDb checkpoints found under Results/rwkv7-imdb-*")

    print("\n=== 2. Neural Checkpoints on internal_val (n=2,500, L<=256) ===", flush=True)
    logits_map: dict[str, torch.Tensor] = {}
    for name, path, w, h, ff in ckpts:
        ts = time.perf_counter()
        lg = eval_ckpt_logits(path, data, data.internal_val, width=w, heads=h, ff_width=ff, device=device)
        logits_map[name] = lg
        pred = lg.argmax(dim=-1)
        acc = float((pred == val_labels).float().mean())
        acc_neg = float((pred[val_labels == 0] == 0).float().mean())
        acc_pos = float((pred[val_labels == 1] == 1).float().mean())
        nll = float(F.cross_entropy(lg, val_labels))

        diff = lg[:, 1] - lg[:, 0]
        best_b, best_b_acc = 0.0, acc
        for bi in range(-200, 201):
            b = bi * 0.01
            a = float(((diff + b >= 0).long() == val_labels).float().mean())
            if a > best_b_acc:
                best_b_acc, best_b = a, b
        best_T, best_T_nll = 1.0, nll
        for ti in range(5, 40):
            temp = ti * 0.1
            tn = float(F.cross_entropy(lg / temp, val_labels))
            if tn < best_T_nll:
                best_T_nll, best_T = tn, temp

        report["models"][name] = {
            "acc": acc,
            "acc_neg": acc_neg,
            "acc_pos": acc_pos,
            "bias_opt": best_b,
            "bias_opt_acc": best_b_acc,
            "nll": nll,
            "temp_opt": best_T,
            "temp_opt_nll": best_T_nll,
        }
        print(
            f"  {name:<22}: acc={acc * 100:.2f}% (neg={acc_neg * 100:.2f}%, pos={acc_pos * 100:.2f}%, "
            f"bias_opt={best_b:+.2f}->{best_b_acc * 100:.2f}%) nll={nll:.4f} (T={best_T:.1f}->{best_T_nll:.4f}) "
            f"[{time.perf_counter() - ts:.1f}s]",
            flush=True,
        )

    # 3. Agreement, Ensemble & Consensus Errors
    primary_name = ckpts[0][0]
    y = val_labels
    p_nb256 = nb_results["NBSVM_1-2g_L256_FullV"][2]
    p_nbfull = nb_results["NBSVM_1-2g_FullLen_FullV"][2]
    ens_neural = sum(F.softmax(logits_map[n], -1)[:, 1] for n, *_ in ckpts) / float(len(ckpts))
    ens_all = 0.5 * ens_neural + 0.5 * p_nb256
    ens_all_full = 0.5 * ens_neural + 0.5 * p_nbfull

    c_map = {n: (logits_map[n].argmax(-1) == y) for n, *_ in ckpts}
    c_prim = c_map[primary_name]
    c_nb = (p_nb256 >= 0.5).long() == y
    c_nbf = (p_nbfull >= 0.5).long() == y

    all_neural_wrong = torch.ones_like(y, dtype=torch.bool)
    for n, *_ in ckpts:
        all_neural_wrong &= ~c_map[n]
    all_plus_nb256_wrong = all_neural_wrong & (~c_nb)
    all_plus_nbfull_wrong = all_plus_nb256_wrong & (~c_nbf)

    n_err = int((~c_prim).sum())
    print("\n=== 3. Agreement, Ensemble & Oracle (Val n=2,500) ===", flush=True)
    print(f"  {len(ckpts)}-Neural Softmax Ensemble (L256): {((ens_neural >= 0.5).long() == y).float().mean().item() * 100:.2f}%")
    print(f"  {len(ckpts)}-Neural + NBSVM(L256) Ensemble : {((ens_all >= 0.5).long() == y).float().mean().item() * 100:.2f}%")
    print(f"  {len(ckpts)}-Neural + NBSVM(Full) Ensemble : {((ens_all_full >= 0.5).long() == y).float().mean().item() * 100:.2f}%")
    print(f"  {primary_name} total errors      : {n_err}/{len(y)} ({n_err / len(y) * 100:.2f}%)")
    print(f"  ALL {len(ckpts)} neural models wrong       : {int(all_neural_wrong.sum())}/{len(y)} ({int(all_neural_wrong.sum()) / max(n_err, 1) * 100:.1f}% of {primary_name} errors)")
    print(f"  ALL {len(ckpts)} neural + NBSVM(256) wrong : {int(all_plus_nb256_wrong.sum())}/{len(y)} ({int(all_plus_nb256_wrong.sum()) / max(n_err, 1) * 100:.1f}%)")
    print(f"  ALL {len(ckpts)} neural + NBSVM(Full) wrong: {int(all_plus_nbfull_wrong.sum())}/{len(y)} ({int(all_plus_nbfull_wrong.sum()) / max(n_err, 1) * 100:.1f}%)")

    # 4. Star-Rating Breakdown
    print("\n=== 4. Accuracy by Original IMDb Star Rating (Val n=2,500) ===", flush=True)
    for star in (1, 2, 3, 4, 7, 8, 9, 10):
        m = val_ratings == star
        cnt = int(m.sum())
        if cnt == 0:
            continue
        row = {"n": cnt, "NBSVM256": float(c_nb[m].float().mean()), "NBSVMFull": float(c_nbf[m].float().mean())}
        parts = [f"{star:>2}-star (n={cnt:>3}):"]
        for n, *_ in ckpts[:3]:
            val_acc = float(c_map[n][m].float().mean())
            row[n] = val_acc
            parts.append(f"{n}={val_acc * 100:5.1f}%")
        parts.append(f"NBSVM256={row['NBSVM256'] * 100:5.1f}%")
        parts.append(f"NBSVMFull={row['NBSVMFull'] * 100:5.1f}%")
        report["stars"][str(star)] = row
        print("  " + " | ".join(parts))

    # 5. UNK & Length Slices
    print(f"\n=== 5. Failure Mode Slices for {primary_name} (Val n=2,500) ===", flush=True)
    unk_frac = ((data.internal_val.tokens == UNK_ID) & data.internal_val.valid_mask).float().sum(1) / data.internal_val.valid_mask.float().sum(1).clamp(min=1)
    for lo, hi, lbl in [(0.0, 0.02, "UNK <2%"), (0.02, 0.05, "UNK 2-5%"), (0.05, 0.10, "UNK 5-10%"), (0.10, 1.01, "UNK >=10%")]:
        m = (unk_frac >= lo) & (unk_frac < hi)
        if int(m.sum()) == 0:
            continue
        p_acc = float(c_prim[m].float().mean())
        nb_acc = float(c_nb[m].float().mean())
        report["slices"][lbl] = {"n": int(m.sum()), primary_name: p_acc, "NBSVM256": nb_acc}
        print(f"  {lbl:<12} (n={int(m.sum()):>4}): {primary_name}={p_acc * 100:5.1f}% | NBSVM256={nb_acc * 100:5.1f}%")

    for lo, hi, lbl in [(0, 128, "len <128"), (128, 256, "len 128-255"), (256, 512, "len 256-511"), (512, 99999, "len >=512")]:
        m = (val_orig_len >= lo) & (val_orig_len < hi)
        if int(m.sum()) == 0:
            continue
        p_acc = float(c_prim[m].float().mean())
        nb_acc = float(c_nb[m].float().mean())
        nbf_acc = float(c_nbf[m].float().mean())
        report["slices"][lbl] = {"n": int(m.sum()), primary_name: p_acc, "NBSVM256": nb_acc, "NBSVMFull": nbf_acc}
        print(f"  {lbl:<12} (n={int(m.sum()):>4}): {primary_name}={p_acc * 100:5.1f}% | NBSVM256={nb_acc * 100:5.1f}% | NBSVMFull={nbf_acc * 100:5.1f}%")

    # 6. Generalization Gap
    n_fit_sub = min(args.fit_sub_rows, len(data.fit.labels))
    if n_fit_sub > 0:
        print(f"\n=== 6. Generalization Gap (First {n_fit_sub} Fit Rows vs 2,500 Val Rows) ===", flush=True)
        fit_sub = IMDbSplit(
            name="fit_sub",
            tokens=data.fit.tokens[:n_fit_sub],
            valid_mask=data.fit.valid_mask[:n_fit_sub],
            labels=data.fit.labels[:n_fit_sub],
            orig_len=data.fit.orig_len[:n_fit_sub],
            has_contrast=data.fit.has_contrast[:n_fit_sub],
        )
        for name, path, w, h, ff in ckpts[:3]:
            lg_tr = eval_ckpt_logits(path, data, fit_sub, width=w, heads=h, ff_width=ff, device=device)
            tr_acc = float((lg_tr.argmax(-1) == fit_sub.labels).float().mean())
            tr_nll = float(F.cross_entropy(lg_tr, fit_sub.labels))
            va_acc = float((logits_map[name].argmax(-1) == val_labels).float().mean())
            va_nll = float(F.cross_entropy(logits_map[name], val_labels))
            report["gen_gap"][name] = {"fit_acc": tr_acc, "fit_nll": tr_nll, "val_acc": va_acc, "val_nll": va_nll, "gap": tr_acc - va_acc}
            print(
                f"  {name:<22}: fit_acc={tr_acc * 100:.2f}% (nll={tr_nll:.4f}) -> "
                f"val_acc={va_acc * 100:.2f}% (nll={va_nll:.4f}) | gap={(tr_acc - va_acc) * 100:+.2f} pp"
            )

    # 7. High-Confidence Consensus Disagreements
    print("\n=== 7. Top High-Confidence Consensus Errors (All Neural + NBSVM(Full) Disagree with Label) ===", flush=True)
    p_cons = 0.5 * ens_neural + 0.5 * p_nbfull
    p_wrong = torch.where(y == 1, 1.0 - p_cons, p_cons)
    hi_mask = all_plus_nbfull_wrong & (p_wrong >= 0.85)
    print(f"  Consensus wrong with P(opposite) >= 0.85: {int(hi_mask.sum())}/{len(y)} ({int(hi_mask.sum()) / len(y) * 100:.2f}%)")
    top_idx = torch.where(all_plus_nbfull_wrong)[0]
    order = torch.argsort(p_wrong[top_idx], descending=True)
    for rank, k in enumerate(order[: args.top_examples]):
        i = int(top_idx[k])
        toks, lbl, star, text = val_rows[i]
        clean_snip = re.sub(r"\s+", " ", text.replace("<br />", " "))[:240]
        print(f"  #{rank + 1} [y={lbl}, {star}*, len={len(toks)}, P_cons_opp={p_wrong[i]:.3f}]: {clean_snip}...")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
