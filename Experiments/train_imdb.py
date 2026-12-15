"""Official ACL IMDb v1.0 Long-Document (L=256 -> 512) Benchmark for PolarRWKV-7.

Reads ``Data/aclImdb_v1.tar.gz`` strictly read-only (verifying official MD5
``7c2ac02c03563afcf9b574c7e56c153a``) without extracting raw files. Builds a
deterministic stratified internal split from the
25,000 official training reviews (22,500 fit / 2,500 internal val; vocabulary fitted
strictly on ``fit`` only), and evaluates the best validation checkpoint on the 25,000
official test reviews at BOTH:
  - ``L <= 256`` (in-distribution document length), and
  - ``L <= 512`` (2x long-document OOD length extrapolation via O(L) WKV-7 recurrence).

Tracks fine-grained diagnostic slices: short (<128), medium (128-255), long (>=256),
and discourse-contrast reviews (containing ``but / however / although / unfortunately / ...``).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import tarfile
import time

import torch
from torch import Tensor
from torch.nn import functional as F

from Benchmarks.IO import _atomic_write_json, _safe_arm_filename
from Benchmarks.Paths import IMDB_ARCHIVE, IMDB_DIR
from PolarRWKV.v1.model import PolarRWKV7Classifier

from .train_lm import make_rwkv_optimizer
from .train_mnli import compute_mnli_ac_per_syn

VERSION = "polarrwkv7-imdb-v1"
DEFAULT_ARCHIVE = IMDB_ARCHIVE
DEFAULT_CACHE_DIR = IMDB_DIR
IMDB_ARCHIVE_MD5 = "7c2ac02c03563afcf9b574c7e56c153a"

PAD_ID = 0
UNK_ID = 1
MAX_VOCAB = 20000
MIN_FREQ = 3
MAX_LEN_TRAIN = 256
MAX_LEN_TEST = 512

_HTML_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\w\s]")
_MEMBER_RE = re.compile(r"aclImdb/(train|test)/(neg|pos)/(\d+)_(\d+)\.txt$")
_CONTRAST_WORDS = frozenset(
    {
        "but", "however", "although", "though", "unfortunately", "despite",
        "yet", "nevertheless", "nonetheless", "instead", "except", "disappointing",
    }
)


@dataclass(frozen=True)
class IMDbSplit:
    name: str
    tokens: Tensor       # [N, L] int64
    valid_mask: Tensor   # [N, L] bool
    labels: Tensor       # [N] int64 (0=neg, 1=pos)
    orig_len: Tensor     # [N] int64 (pre-truncation token count)
    has_contrast: Tensor # [N] bool


@dataclass(frozen=True)
class IMDbData:
    vocab_size: int
    max_len_train: int
    max_len_test: int
    fit: IMDbSplit
    internal_val: IMDbSplit
    test: IMDbSplit | None
    meta: dict


def tokenize_review(text: str) -> list[str]:
    cleaned = _HTML_BR.sub(" ", text)
    toks = _TOKEN_RE.findall(cleaned.lower())
    return toks if toks else ["<empty>"]


def _encode_imdb_split(
    name: str,
    rows: list[tuple[list[str], int]],
    vocab: dict[str, int],
    max_len: int,
) -> IMDbSplit:
    n = len(rows)
    tokens = torch.zeros((n, max_len), dtype=torch.int64)
    valid_mask = torch.zeros((n, max_len), dtype=torch.bool)
    labels = torch.zeros((n,), dtype=torch.int64)
    orig_len = torch.zeros((n,), dtype=torch.int64)
    has_contrast = torch.zeros((n,), dtype=torch.bool)

    for i, (toks, y) in enumerate(rows):
        orig_len[i] = len(toks)
        has_contrast[i] = any(t in _CONTRAST_WORDS for t in toks)
        clipped = toks[:max_len]
        L = len(clipped)
        tokens[i, :L] = torch.tensor([vocab.get(t, UNK_ID) for t in clipped], dtype=torch.int64)
        valid_mask[i, :L] = True
        labels[i] = y

    return IMDbSplit(
        name=name,
        tokens=tokens,
        valid_mask=valid_mask,
        labels=labels,
        orig_len=orig_len,
        has_contrast=has_contrast,
    )


def load_imdb_data(
    archive_path: Path = DEFAULT_ARCHIVE,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    *,
    val_per_class: int = 1250,
    split_seed: int = 202602,
    load_test: bool = True,
) -> IMDbData:
    """Load official ACL IMDb v1.0 directly from ``tar.gz`` with deterministic caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"imdb_v1_tr{MAX_LEN_TRAIN}_te{MAX_LEN_TEST}_v{MAX_VOCAB}_s{split_seed}_t{int(load_test)}.pt"
    if cache_path.is_file():
        return torch.load(cache_path, weights_only=False)

    if not archive_path.is_file():
        raise FileNotFoundError(f"IMDb archive not found: {archive_path}")
    md5 = hashlib.md5(archive_path.read_bytes()).hexdigest()
    if md5 != IMDB_ARCHIVE_MD5:
        raise ValueError(f"IMDb archive MD5 mismatch: got {md5}, expected {IMDB_ARCHIVE_MD5}")

    train_items: list[tuple[int, int, list[str]]] = []  # (label, doc_idx, toks)
    test_items: list[tuple[int, int, list[str]]] = []

    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            m = _MEMBER_RE.match(member.name)
            if not m:
                continue
            split_name, pol, doc_idx_s, _rating = m.groups()
            if split_name == "test" and not load_test:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            text = fobj.read().decode("utf-8", errors="replace")
            toks = tokenize_review(text)
            label = 1 if pol == "pos" else 0
            rec = (label, int(doc_idx_s), toks)
            if split_name == "train":
                train_items.append(rec)
            else:
                test_items.append(rec)

    train_items.sort(key=lambda r: (r[0], r[1]))
    test_items.sort(key=lambda r: (r[0], r[1]))

    rng = random.Random(split_seed)
    fit_rows: list[tuple[list[str], int]] = []
    val_rows: list[tuple[list[str], int]] = []
    for cls in (0, 1):
        cls_rows = [(toks, lbl) for lbl, _, toks in train_items if lbl == cls]
        rng.shuffle(cls_rows)
        val_rows.extend(cls_rows[:val_per_class])
        fit_rows.extend(cls_rows[val_per_class:])
    rng.shuffle(fit_rows)
    rng.shuffle(val_rows)

    counter: Counter[str] = Counter()
    for toks, _ in fit_rows:
        counter.update(toks)
    vocab: dict[str, int] = {}
    next_id = 2  # 0=PAD, 1=UNK
    for word, freq in counter.most_common():
        if freq < MIN_FREQ or next_id >= MAX_VOCAB:
            break
        vocab[word] = next_id
        next_id += 1
    vocab_size = next_id

    fit_split = _encode_imdb_split("fit", fit_rows, vocab, MAX_LEN_TRAIN)
    val_split = _encode_imdb_split("internal_val", val_rows, vocab, MAX_LEN_TRAIN)
    test_rows = [(toks, lbl) for lbl, _, toks in test_items]
    test_split = _encode_imdb_split("test", test_rows, vocab, MAX_LEN_TEST) if load_test else None

    data = IMDbData(
        vocab_size=vocab_size,
        max_len_train=MAX_LEN_TRAIN,
        max_len_test=MAX_LEN_TEST,
        fit=fit_split,
        internal_val=val_split,
        test=test_split,
        meta={
            "archive_md5": md5,
            "vocab_size": vocab_size,
            "n_fit": len(fit_rows),
            "n_internal_val": len(val_rows),
            "n_test": len(test_rows) if test_split is not None else 0,
            "max_len_train": MAX_LEN_TRAIN,
            "max_len_test": MAX_LEN_TEST,
            "split_seed": split_seed,
        },
    )
    torch.save(data, cache_path)
    return data


def get_imdb_arm_configs(arm_set: str) -> list[dict]:
    base_spike = {
        "mode": "signed",
        "r_mode": "binary",
        "k_mode": "binary",
        "v_mode": "signed",
        "o_mode": "signed",
        "in_mode": "signed",
        "e_mode": "signed",
        "f1_mode": "signed",
        "f2_mode": "binary_sq",
        "deep_mode": "signed",
        "embed_mode": "stateless",
        "use_delta": True,
        "surrogate": "mode_matched",
        "default_steps": 4,
        "depth_scaled_init": True,
    }
    base_cont = {
        "mode": "continuous",
        "embed_mode": "continuous",
        "use_delta": True,
        "surrogate": "atan",
        "default_steps": 1,
        "depth_scaled_init": True,
    }
    if arm_set == "imdb_smoke":
        return [
            {**base_spike, "name": "rwkv7:L2_T4_sq", "n_layers": 2, "use_v_first": False, "use_out_gate": False},
            {**base_spike, "name": "rwkv7:L6_T4_sq_goose", "n_layers": 6, "use_v_first": True, "use_out_gate": True},
        ]
    if arm_set == "imdb_depth_4arm":
        return [
            {**base_spike, "name": "rwkv7:L2_T4_sq", "n_layers": 2, "use_v_first": False, "use_out_gate": False},
            {**base_spike, "name": "rwkv7:L6_T4_sq", "n_layers": 6, "use_v_first": False, "use_out_gate": False},
            {**base_spike, "name": "rwkv7:L6_T4_sq_goose", "n_layers": 6, "use_v_first": True, "use_out_gate": True},
            {**base_cont, "name": "rwkv7:L6_cont_goose", "n_layers": 6, "use_v_first": True, "use_out_gate": True},
        ]
    if arm_set == "imdb_L8_extra":
        return [
            {**base_spike, "name": "rwkv7:L8_T4_sq", "n_layers": 8, "use_v_first": False, "use_out_gate": False},
            {**base_spike, "name": "rwkv7:L8_T4_sq_goose", "n_layers": 8, "use_v_first": True, "use_out_gate": True},
            {**base_cont, "name": "rwkv7:L8_cont_goose", "n_layers": 8, "use_v_first": True, "use_out_gate": True},
        ]
    if arm_set == "imdb_wide_2arm":
        return [
            {**base_spike, "name": "rwkv7:L6_d256_T4_sq_goose", "n_layers": 6, "use_v_first": True, "use_out_gate": True},
            {**base_cont, "name": "rwkv7:L6_d256_cont_goose", "n_layers": 6, "use_v_first": True, "use_out_gate": True},
        ]
    if arm_set == "imdb_delta_ablation":
        return [
            {**base_spike, "name": "rwkv7:L6_T4_sq_nodelta", "n_layers": 6, "use_delta": False, "use_v_first": True, "use_out_gate": True},
            {**base_spike, "name": "rwkv7:L2_T1_delta", "n_layers": 2, "f2_mode": "signed", "default_steps": 1, "use_v_first": False, "use_out_gate": False},
        ]
    raise ValueError(f"unknown imdb arm_set: {arm_set!r}")


def _trim_doc_batch(tok: Tensor, vm: Tensor) -> tuple[Tensor, Tensor]:
    max_l = max(int(vm.sum(dim=1).max().item()), 1)
    if max_l < tok.shape[1]:
        return tok[:, :max_l], vm[:, :max_l]
    return tok, vm


@torch.no_grad()
def evaluate_imdb(
    model: PolarRWKV7Classifier,
    split: IMDbSplit,
    device: torch.device,
    *,
    max_len: int | None = None,
    batch_size: int = 128,
    max_rows: int = 0,
    collect_details: bool = True,
) -> dict:
    model.eval()
    n = len(split.labels) if max_rows <= 0 else min(len(split.labels), max_rows)
    eff_len = split.tokens.shape[1] if max_len is None else min(int(max_len), split.tokens.shape[1])

    loss_sum = 0.0
    preds_all: list[Tensor] = []
    site_acc: dict[str, list[float]] = {}
    wkv_acc: dict[int, dict[str, float]] = {}

    def add_site(key: str, d: dict[str, float] | None) -> None:
        if d is None or "events" not in d:
            return
        acc = site_acc.setdefault(key, [0.0, 0.0, 0.0, 0.0, 1.0])
        acc[0] += d["events"]
        acc[1] += d["neg"]
        acc[2] += d["denom"]
        acc[3] += d.get("nz", d["events"])
        acc[4] = d.get("steps", 1.0)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        tok = split.tokens[s:e, :eff_len].to(device)
        vm = split.valid_mask[s:e, :eff_len].to(device)
        y = split.labels[s:e].to(device)
        tok, vm = _trim_doc_batch(tok, vm)

        if collect_details:
            logits, _, stats = model(tok, vm, details=True)
        else:
            logits, _ = model(tok, vm, details=False)
            stats = None

        loss_sum += float(F.cross_entropy(logits, y, reduction="sum").item())
        preds_all.append(logits.argmax(dim=-1).cpu())

        if collect_details and stats is not None:
            add_site("E", stats["embed"])
            add_site("D", stats["deep"])
            for li, blk in enumerate(stats["blocks"]):
                for sname, sd in blk["sites"].items():
                    add_site(sname, sd)
                w = blk["wkv"]
                if w is not None:
                    wa = wkv_acc.setdefault(li, {"_n": 0.0})
                    wa["_n"] += 1.0
                    for k, v in w.items():
                        if k == "state_abs_max":
                            wa[k] = max(wa.get(k, 0.0), float(v))
                        else:
                            wa[k] = wa.get(k, 0.0) + float(v)

    preds = torch.cat(preds_all, dim=0)
    y_true = split.labels[:n]
    correct = preds == y_true
    olen = split.orig_len[:n]
    contr = split.has_contrast[:n]

    def _macc(mask: Tensor) -> float:
        cnt = int(mask.sum().item())
        return float(correct[mask].float().mean().item()) if cnt > 0 else 0.0

    out: dict = {
        "n": n,
        "eval_max_len": eff_len,
        "nll": loss_sum / max(n, 1),
        "acc": float(correct.float().mean().item()),
        "acc_neg": _macc(y_true == 0),
        "acc_pos": _macc(y_true == 1),
        "acc_short": _macc(olen < 128),
        "acc_med": _macc((olen >= 128) & (olen < 256)),
        "acc_long": _macc(olen >= 256),
        "acc_contrast": _macc(contr),
        "n_short": int((olen < 128).sum().item()),
        "n_med": int(((olen >= 128) & (olen < 256)).sum().item()),
        "n_long": int((olen >= 256).sum().item()),
        "n_contrast": int(contr.sum().item()),
    }

    if collect_details:
        sites = {}
        for k, (ev, ng, den, nz, steps) in site_acc.items():
            d = max(den, 1.0)
            sites[k] = {
                "rate": ev / d,
                "active_frac": nz / d,
                "spike_count_mean": (ev / d) * steps,
                "steps": int(steps),
                "neg_frac": ng / max(ev, 1.0),
            }
        wkv_layers = {}
        for li, wa in sorted(wkv_acc.items()):
            nb = max(wa["_n"], 1.0)
            wkv_layers[f"L{li}"] = {
                k: (v if k == "state_abs_max" else v / nb)
                for k, v in wa.items()
                if k != "_n"
            }
        out["sites"] = sites
        out["ac_per_syn"] = compute_mnli_ac_per_syn(model, sites)
        out["wkv_layers"] = wkv_layers
    return out


def run_imdb_arm(
    cfg: dict,
    data: IMDbData,
    *,
    seed: int,
    width: int,
    heads: int,
    ff_width: int,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    eval_every: int,
    calib_rows: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    rate_lambda: float,
    eval_test: bool,
    device: torch.device,
    ckpt_path: Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    n_layers = int(cfg["n_layers"])
    model = PolarRWKV7Classifier(
        vocab_size=data.vocab_size,
        num_classes=2,
        num_segments=1,
        n_layers=n_layers,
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
        pair_mode=False,
        dropout=dropout,
        seed=seed,
    ).to(device)
    model.calibrate_rows(
        data.fit.tokens,
        data.fit.valid_mask,
        seg_ids=None,
        max_rows=min(len(data.fit.labels), calib_rows),
        batch_size=max(1, batch_size // max(1, grad_accum)),
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_params = n_params - model.token_embedding.weight.numel()

    opt = make_rwkv_optimizer(model, lr=lr, weight_decay=weight_decay)
    warmup = min(140, max(1, max_steps // 10))
    n_fit = len(data.fit.labels)
    gen = torch.Generator(device="cpu").manual_seed(seed * 10007 + 202602)

    history: list[dict] = []
    best_acc, best_nll, best_step = -1.0, float("inf"), 0
    best_state: dict[str, Tensor] | None = None
    train_loss_last, grad_norm_last = 0.0, 0.0

    for step in range(1, max_steps + 1):
        model.train()
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, max_steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        ga = max(1, int(grad_accum))
        if batch_size % ga != 0:
            raise ValueError(f"batch_size ({batch_size}) must be divisible by grad_accum ({ga})")
        mb = batch_size // ga
        idx_all = torch.randint(0, n_fit, (batch_size,), generator=gen)
        opt.zero_grad(set_to_none=True)
        ce_accum = 0.0
        for g_i in range(ga):
            idx = idx_all[g_i * mb : (g_i + 1) * mb]
            tok = data.fit.tokens[idx].to(device)
            vm = data.fit.valid_mask[idx].to(device)
            y = data.fit.labels[idx].to(device)
            tok, vm = _trim_doc_batch(tok, vm)
            logits, rl = model(tok, vm)
            ce = F.cross_entropy(logits, y)
            loss = (ce + rate_lambda * rl) / float(ga)
            loss.backward()
            ce_accum += float(ce.item()) / float(ga)
        grad_norm_last = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
        opt.step()
        train_loss_last = ce_accum

        if (eval_every > 0 and step % eval_every == 0) or step == max_steps:
            ev = evaluate_imdb(model, data.internal_val, device, max_len=MAX_LEN_TRAIN, batch_size=128, collect_details=False)
            history.append(
                {
                    "step": step,
                    "val_acc": ev["acc"],
                    "val_nll": ev["nll"],
                    "val_long": ev["acc_long"],
                    "val_contrast": ev["acc_contrast"],
                }
            )
            if ev["acc"] > best_acc or (ev["acc"] == best_acc and ev["nll"] < best_nll):
                best_acc = ev["acc"]
                best_nll = ev["nll"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg, "seed": seed, "best_step": best_step, "best_model": best_state}, ckpt_path)

    val = evaluate_imdb(model, data.internal_val, device, max_len=MAX_LEN_TRAIN, batch_size=64, collect_details=True)
    test_256 = None
    test_512 = None
    if eval_test and data.test is not None:
        # Fast WY forward (collect_details=False) on full 25,000 test reviews at both L=256 and L=512
        test_256 = evaluate_imdb(model, data.test, device, max_len=MAX_LEN_TRAIN, batch_size=64, collect_details=False)
        test_512 = evaluate_imdb(model, data.test, device, max_len=MAX_LEN_TEST, batch_size=64, collect_details=False)

    elapsed = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "name": cfg["name"],
        "config": cfg,
        "seed": seed,
        "n_layers": n_layers,
        "width": width,
        "heads": heads,
        "ff_width": ff_width,
        "vocab_size": data.vocab_size,
        "n_params": n_params,
        "backbone_params": backbone_params,
        "max_steps": max_steps,
        "batch_size": batch_size,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "best_step": best_step,
        "train_loss_last": train_loss_last,
        "grad_norm_last": grad_norm_last,
        "elapsed_s": elapsed,
        "peak_vram_mb": peak_vram_mb,
        "history": history,
        "val": val,
        "test_256": test_256,
        "test_512": test_512,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PolarRWKV-7 ACL IMDb v1.0 Long-Document Benchmark")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm-set", default="imdb_depth_4arm",
                        choices=("imdb_smoke", "imdb_depth_4arm", "imdb_L8_extra", "imdb_wide_2arm", "imdb_delta_ablation"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff-width", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=1400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=350)
    parser.add_argument("--calib-rows", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--rate-lambda", type=float, default=0.50)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    data = load_imdb_data(args.archive, args.cache_dir, load_test=args.eval_test)
    arms = get_imdb_arm_configs(args.arm_set)
    pkg_dir = Path(__file__).resolve().parent
    code_hashes = {
        fn: hashlib.sha256((pkg_dir / fn).read_bytes()).hexdigest()
        for fn in ("quantizer.py", "wkv7.py", "model.py", "train_imdb.py")
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    units_dir = args.output_dir / f"units_{args.arm_set}_s{args.max_steps}"
    units_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_all = time.perf_counter()

    for seed in args.seeds:
        for cfg in arms:
            unit_path = units_dir / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.json"
            if unit_path.exists():
                rec = json.loads(unit_path.read_text(encoding="utf-8"))
                if (not args.eval_test) or (rec.get("test_512") is not None):
                    results.append(rec)
                    print(f"[seed {seed}] {cfg['name']:<22} [cached] val={rec['val']['acc']*100:.2f}%", flush=True)
                    continue

            ckpt_path = (
                args.output_dir / "checkpoints" / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.pt"
                if args.save_ckpt
                else None
            )
            rec = run_imdb_arm(
                cfg,
                data,
                seed=seed,
                width=args.width,
                heads=args.heads,
                ff_width=args.ff_width,
                max_steps=args.max_steps,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                eval_every=args.eval_every,
                calib_rows=args.calib_rows,
                lr=args.lr,
                weight_decay=args.weight_decay,
                dropout=args.dropout,
                rate_lambda=args.rate_lambda,
                eval_test=args.eval_test,
                device=device,
                ckpt_path=ckpt_path,
            )
            _atomic_write_json(unit_path, rec)
            results.append(rec)

            v = rec["val"]
            t256 = rec["test_256"]
            t512 = rec["test_512"]
            wkv = v.get("wkv_layers", {})
            ne = [x["a_neg_eig_frac"] for x in wkv.values() if "a_neg_eig_frac" in x]
            ne_s = f"{100.0 * sum(ne) / len(ne):.1f}%" if ne else "n/a"
            ac_s = f"{v['ac_per_syn']:.3f}" if v.get("ac_per_syn") is not None else "FP32"
            test_s = ""
            if t256 is not None and t512 is not None:
                test_s = (
                    f" | TEST256={t256['acc']*100:.2f}% (long={t256['acc_long']*100:.1f}%) "
                    f"TEST512={t512['acc']*100:.2f}% (long={t512['acc_long']*100:.1f}%, contr={t512['acc_contrast']*100:.1f}%)"
                )
            print(
                f"[seed {seed}] {cfg['name']:<22} L={cfg['n_layers']} best@{rec['best_step']:>4} "
                f"val={v['acc']*100:.2f}% (nll={v['nll']:.4f}){test_s} negEig={ne_s} AC/syn={ac_s} ({rec['elapsed_s']:.1f}s)",
                flush=True,
            )

    summary = {
        "version": VERSION,
        "arm_set": args.arm_set,
        "seeds": args.seeds,
        "width": args.width,
        "heads": args.heads,
        "ff_width": args.ff_width,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "rate_lambda": args.rate_lambda,
        "eval_test": args.eval_test,
        "device": str(device),
        "elapsed_total_s": time.perf_counter() - t_all,
        "data_meta": data.meta,
        "code_hashes": code_hashes,
        "results": results,
    }
    seed_tag = "-".join(str(s) for s in args.seeds)
    summary_path = args.output_dir / f"summary_{args.arm_set}_s{args.max_steps}_seeds{seed_tag}.json"
    _atomic_write_json(summary_path, summary)
    print(f"Saved summary to {summary_path} (SHA-256: {hashlib.sha256(summary_path.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
