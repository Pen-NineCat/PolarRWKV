"""Byte-level GLUE-8 fine-tuning benchmark for pretrained PolarRWKV-7 L=8 d=256 checkpoints.

Transfers 100% of pretrained weights (``token_embedding``, ``embed_quant``, ``embed_out``,
all 8 ``PolarRWKV7Block`` layers, and ``deep_quant``) from the causal 17-author Byte LM
checkpoints (``VOCAB_SIZE=259``, zero OOV, 100% AC-only linear projections) and fine-tunes
strictly head-to-head (All-Spiking ``T=4+sq+Goose`` vs Continuous FP32 ``cont+Goose``) on
all 8 standard GLUE tasks (excluding WNLI):
  - Single-sentence: CoLA (MCC), SST-2 (Acc)
  - Sentence-pair: MRPC (F1/Acc), STS-B (Pearson/Spearman), RTE (Acc),
                   QNLI (Acc), QQP (Acc/F1), MNLI (dev_matched / dev_mismatched Acc)

Reads SST-2 from ``Data/SST-2.zip``, MNLI from ``Data/multinli_1.0/``, and the remaining
6 tasks from ``Data/glue/`` strictly read-only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import zipfile

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from Benchmarks.ByteLM import BOS_ID, BYTE_OFFSET, EOS_ID, PAD_ID, VOCAB_SIZE
from Benchmarks.IO import _atomic_write_json, _safe_arm_filename
from PolarRWKV.v1.model import PolarRWKV7LM, _analyze_valid_mask
from PolarRWKV.v1.quantizer import rate_loss, stdnorm_last

from Benchmarks.Paths import GLUE_DIR, MNLI_DIR, RESULTS_DIR, SST2_ZIP
from .train_lm_long import compute_long_lm_ac_per_syn

VERSION = "polarrwkv7-byte-glue8-v1"
DEFAULT_GLUE_DIR = GLUE_DIR
DEFAULT_SST2_ZIP = SST2_ZIP
DEFAULT_MNLI_DIR = MNLI_DIR
DEFAULT_CKPT_DIR = RESULTS_DIR / "rwkv7-long-lm-L8-d256-ctx256" / "checkpoints"

ALL_GLUE8_TASKS: tuple[str, ...] = ("rte", "mrpc", "stsb", "cola", "sst2", "qnli", "qqp", "mnli")


@dataclass(frozen=True)
class TaskSpec:
    name: str
    is_pair: bool
    is_regression: bool
    num_outputs: int
    max_s1: int
    max_s2: int
    batch_size: int
    grad_accum: int
    max_steps: int
    eval_every: int
    dropout: float
    weight_decay: float
    primary_metric: str


TASK_SPECS: dict[str, TaskSpec] = {
    "rte": TaskSpec("rte", True, False, 2, 384, 192, 32, 4, 480, 80, 0.25, 0.10, "acc"),
    "mrpc": TaskSpec("mrpc", True, False, 2, 192, 192, 32, 2, 690, 115, 0.25, 0.10, "f1_acc_avg"),
    "stsb": TaskSpec("stsb", True, True, 1, 192, 192, 32, 2, 900, 150, 0.25, 0.10, "corr_avg"),
    "cola": TaskSpec("cola", False, False, 2, 192, 0, 32, 1, 1350, 225, 0.25, 0.10, "mcc"),
    "sst2": TaskSpec("sst2", False, False, 2, 256, 0, 64, 2, 2000, 400, 0.15, 0.05, "acc"),
    "qnli": TaskSpec("qnli", True, False, 2, 128, 256, 32, 2, 2000, 400, 0.15, 0.05, "acc"),
    "qqp": TaskSpec("qqp", True, False, 2, 160, 160, 32, 2, 2000, 500, 0.15, 0.05, "acc_f1_avg"),
    "mnli": TaskSpec("mnli", True, False, 3, 256, 128, 32, 2, 2500, 500, 0.15, 0.05, "mnli_avg"),
}


@dataclass(frozen=True)
class ByteGLUESplit:
    name: str
    tokens: Tensor      # [N, L] int64
    valid_mask: Tensor  # [N, L] bool
    s1_mask: Tensor     # [N, L] bool
    s2_mask: Tensor     # [N, L] bool (all-False for single-sentence tasks)
    labels: Tensor      # [N] int64 for classification, float32 in [0, 5] for STS-B


def _encode_byte_rows(
    name: str,
    rows: list[tuple[str, str | None, float | int]],
    spec: TaskSpec,
) -> ByteGLUESplit:
    n = len(rows)
    encoded_seqs: list[tuple[list[int], int, int]] = []
    max_l = 1
    for s1, s2, _ in rows:
        b1 = [b + BYTE_OFFSET for b in s1.encode("utf-8", errors="replace")[: spec.max_s1]]
        if spec.is_pair:
            assert s2 is not None
            b2 = [b + BYTE_OFFSET for b in s2.encode("utf-8", errors="replace")[: spec.max_s2]]
            seq = [BOS_ID] + b1 + [EOS_ID] + b2 + [EOS_ID]
            l1 = 1 + len(b1)  # covers BOS + s1
            l2_start = l1 + 1  # skips separator EOS, covers s2 + trailing EOS
        else:
            seq = [BOS_ID] + b1 + [EOS_ID]
            l1 = len(seq)
            l2_start = len(seq)
        encoded_seqs.append((seq, l1, l2_start))
        if len(seq) > max_l:
            max_l = len(seq)

    tokens = torch.full((n, max_l), PAD_ID, dtype=torch.int64)
    valid_mask = torch.zeros((n, max_l), dtype=torch.bool)
    s1_mask = torch.zeros((n, max_l), dtype=torch.bool)
    s2_mask = torch.zeros((n, max_l), dtype=torch.bool)
    for i, (seq, l1, l2_start) in enumerate(encoded_seqs):
        L = len(seq)
        tokens[i, :L] = torch.tensor(seq, dtype=torch.int64)
        valid_mask[i, :L] = True
        s1_mask[i, :l1] = True
        if spec.is_pair and l2_start < L:
            s2_mask[i, l2_start:L] = True

    if spec.is_regression:
        labels = torch.tensor([float(r[2]) for r in rows], dtype=torch.float32)
    else:
        labels = torch.tensor([int(r[2]) for r in rows], dtype=torch.int64)
    return ByteGLUESplit(name=name, tokens=tokens, valid_mask=valid_mask, s1_mask=s1_mask, s2_mask=s2_mask, labels=labels)


def load_glue_task(
    task: str,
    *,
    glue_dir: Path = DEFAULT_GLUE_DIR,
    sst2_zip: Path = DEFAULT_SST2_ZIP,
    mnli_dir: Path = DEFAULT_MNLI_DIR,
) -> tuple[ByteGLUESplit, dict[str, ByteGLUESplit]]:
    """Load official train and dev split(s) for a GLUE-8 task."""
    spec = TASK_SPECS[task]

    if task == "cola":
        with zipfile.ZipFile(glue_dir / "CoLA.zip") as zf:
            def _parse_cola(fn: str):
                out = []
                for ln in zf.read(fn).decode("utf-8", errors="replace").splitlines():
                    if not ln.strip():
                        continue
                    cols = ln.split("\t")
                    if len(cols) >= 4:
                        out.append((cols[3], None, int(cols[1])))
                return out
            tr_rows = _parse_cola("CoLA/train.tsv")
            dv_rows = _parse_cola("CoLA/dev.tsv")
        return _encode_byte_rows("train", tr_rows, spec), {"dev": _encode_byte_rows("dev", dv_rows, spec)}

    if task == "sst2":
        with zipfile.ZipFile(sst2_zip) as zf:
            def _parse_sst2(fn: str):
                out = []
                for ln in zf.read(fn).decode("utf-8", errors="replace").splitlines()[1:]:
                    cols = ln.split("\t")
                    if len(cols) >= 2:
                        out.append((cols[0].strip(), None, int(cols[1].strip())))
                return out
            tr_rows = _parse_sst2("SST-2/train.tsv")
            dv_rows = _parse_sst2("SST-2/dev.tsv")
        return _encode_byte_rows("train", tr_rows, spec), {"dev": _encode_byte_rows("dev", dv_rows, spec)}

    if task == "mrpc":
        mrpc_dir = glue_dir / "MRPC"
        dev_ids: set[tuple[str, str]] = set()
        for ln in (mrpc_dir / "dev_ids.tsv").read_text(encoding="utf-8-sig", errors="replace").splitlines():
            cols = ln.strip().split("\t")
            if len(cols) >= 2:
                dev_ids.add((cols[0], cols[1]))
        tr_rows, dv_rows = [], []
        for ln in (mrpc_dir / "msr_paraphrase_train.txt").read_text(encoding="utf-8-sig", errors="replace").splitlines()[1:]:
            cols = ln.split("\t")
            if len(cols) < 5:
                continue
            row = (cols[3].strip(), cols[4].strip(), int(cols[0].strip()))
            if (cols[1].strip(), cols[2].strip()) in dev_ids:
                dv_rows.append(row)
            else:
                tr_rows.append(row)
        return _encode_byte_rows("train", tr_rows, spec), {"dev": _encode_byte_rows("dev", dv_rows, spec)}

    if task == "stsb":
        with zipfile.ZipFile(glue_dir / "STS-B.zip") as zf:
            def _parse_stsb(fn: str):
                out = []
                for ln in zf.read(fn).decode("utf-8", errors="replace").splitlines()[1:]:
                    cols = ln.split("\t")
                    if len(cols) >= 10:
                        out.append((cols[7].strip(), cols[8].strip(), float(cols[9].strip())))
                return out
            tr_rows = _parse_stsb("STS-B/train.tsv")
            dv_rows = _parse_stsb("STS-B/dev.tsv")
        return _encode_byte_rows("train", tr_rows, spec), {"dev": _encode_byte_rows("dev", dv_rows, spec)}

    if task == "rte":
        lbl_map = {"entailment": 1, "not_entailment": 0}
        with zipfile.ZipFile(glue_dir / "RTE.zip") as zf:
            def _parse_rte(fn: str):
                out = []
                for ln in zf.read(fn).decode("utf-8", errors="replace").splitlines()[1:]:
                    cols = ln.split("\t")
                    if len(cols) >= 4 and cols[3].strip() in lbl_map:
                        out.append((cols[1].strip(), cols[2].strip(), lbl_map[cols[3].strip()]))
                return out
            tr_rows = _parse_rte("RTE/train.tsv")
            dv_rows = _parse_rte("RTE/dev.tsv")
        return _encode_byte_rows("train", tr_rows, spec), {"dev": _encode_byte_rows("dev", dv_rows, spec)}

    if task == "qnli":
        lbl_map = {"entailment": 1, "not_entailment": 0}
        with zipfile.ZipFile(glue_dir / "QNLI.zip") as zf:
            def _parse_qnli(fn: str):
                out = []
                for ln in zf.read(fn).decode("utf-8", errors="replace").splitlines()[1:]:
                    cols = ln.split("\t")
                    if len(cols) >= 4 and cols[3].strip() in lbl_map:
                        out.append((cols[1].strip(), cols[2].strip(), lbl_map[cols[3].strip()]))
                return out
            tr_rows = _parse_qnli("QNLI/train.tsv")
            dv_rows = _parse_qnli("QNLI/dev.tsv")
        return _encode_byte_rows("train", tr_rows, spec), {"dev": _encode_byte_rows("dev", dv_rows, spec)}

    if task == "qqp":
        with zipfile.ZipFile(glue_dir / "QQP.zip") as zf:
            def _parse_qqp(fn: str):
                out = []
                for ln in zf.read(fn).decode("utf-8", errors="replace").splitlines()[1:]:
                    cols = ln.split("\t")
                    if len(cols) >= 6 and cols[5].strip() in ("0", "1"):
                        out.append((cols[3].strip(), cols[4].strip(), int(cols[5].strip())))
                return out
            tr_rows = _parse_qqp("QQP/train.tsv")
            dv_rows = _parse_qqp("QQP/dev.tsv")
        return _encode_byte_rows("train", tr_rows, spec), {"dev": _encode_byte_rows("dev", dv_rows, spec)}

    if task == "mnli":
        lbl_map = {"entailment": 0, "neutral": 1, "contradiction": 2}
        def _parse_mnli(path: Path):
            out = []
            with path.open("r", encoding="utf-8") as f:
                for ln in f:
                    obj = json.loads(ln)
                    gl = obj.get("gold_label", "-")
                    if gl in lbl_map:
                        out.append((obj["sentence1"], obj["sentence2"], lbl_map[gl]))
            return out
        tr_rows = _parse_mnli(mnli_dir / "multinli_1.0_train.jsonl")
        dm_rows = _parse_mnli(mnli_dir / "multinli_1.0_dev_matched.jsonl")
        dmm_rows = _parse_mnli(mnli_dir / "multinli_1.0_dev_mismatched.jsonl")
        return _encode_byte_rows("train", tr_rows, spec), {
            "dev_matched": _encode_byte_rows("dev_matched", dm_rows, spec),
            "dev_mismatched": _encode_byte_rows("dev_mismatched", dmm_rows, spec),
        }

    raise ValueError(f"unknown GLUE task: {task!r}")


# ------------------------------------------------------------------
# Zero-dependency exact official GLUE metrics
# ------------------------------------------------------------------
def _binary_f1_acc_mcc(preds: Tensor, y: Tensor) -> dict[str, float]:
    tp = float(((preds == 1) & (y == 1)).sum().item())
    tn = float(((preds == 0) & (y == 0)).sum().item())
    fp = float(((preds == 1) & (y == 0)).sum().item())
    fn = float(((preds == 0) & (y == 1)).sum().item())
    acc = (tp + tn) / max(tp + tn + fp + fn, 1.0)
    f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom > 0.0 else 0.0
    return {"acc": acc, "f1": f1, "mcc": mcc}


def _pearson(x: Tensor, y: Tensor) -> float:
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(xm.norm().item() * ym.norm().item())
    return float((xm * ym).sum().item() / denom) if denom > 1e-12 else 0.0


def _average_ranks(x: Tensor) -> Tensor:
    """Exact tie-averaged ranks for Spearman correlation (matches scipy.stats.spearmanr)."""
    n = x.numel()
    order = torch.argsort(x, stable=True)
    xs = x[order]
    ranks = torch.empty(n, dtype=torch.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_task_metrics(task: str, outputs: Tensor, labels: Tensor) -> dict[str, float]:
    spec = TASK_SPECS[task]
    if spec.is_regression:
        pred_s = (outputs.squeeze(-1).double() * 5.0).clamp(0.0, 5.0)
        y_s = labels.double()
        p = _pearson(pred_s, y_s)
        s = _pearson(_average_ranks(pred_s), _average_ranks(y_s))
        mse = float(((pred_s - y_s) ** 2).mean().item())
        return {"pearson": p, "spearman": s, "corr_avg": 0.5 * (p + s), "mse": mse, "primary": 0.5 * (p + s)}

    preds = outputs.argmax(dim=-1)
    nll = float(F.cross_entropy(outputs.float(), labels.long()).item())
    if spec.num_outputs == 2:
        m = _binary_f1_acc_mcc(preds, labels)
        m["nll"] = nll
        if task == "cola":
            m["primary"] = m["mcc"]
        elif task == "mrpc":
            m["f1_acc_avg"] = 0.5 * (m["f1"] + m["acc"])
            m["primary"] = m["f1_acc_avg"]
        elif task == "qqp":
            m["acc_f1_avg"] = 0.5 * (m["acc"] + m["f1"])
            m["primary"] = m["acc_f1_avg"]
        else:
            m["primary"] = m["acc"]
        return m

    acc = float((preds == labels).float().mean().item())
    return {"acc": acc, "nll": nll, "primary": acc}


# ------------------------------------------------------------------
# Pretrained PolarRWKV-7 Byte LM -> 100% AC-only GLUE Wrapper
# ------------------------------------------------------------------
class PolarRWKV7ByteGLUE(nn.Module):
    """Wraps pretrained ``PolarRWKV7LM`` backbone with an AC-only pooled head over ``deep`` spikes."""

    def __init__(
        self,
        backbone: PolarRWKV7LM,
        *,
        is_pair: bool,
        num_outputs: int,
        dropout: float = 0.15,
        head_seed: int = 0,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.is_pair = bool(is_pair)
        self.num_outputs = int(num_outputs)
        self.drop = nn.Dropout(dropout)
        feat_dim = (3 if is_pair else 2) * backbone.width
        gen = torch.Generator(device="cpu").manual_seed(head_seed + 99991)
        self.head = nn.Linear(feat_dim, num_outputs, bias=True)
        with torch.no_grad():
            w = torch.empty_like(self.head.weight).normal_(0.0, 1.0 / math.sqrt(feat_dim), generator=gen)
            self.head.weight.copy_(w)
            self.head.bias.zero_()

    @staticmethod
    def _masked_mean(x: Tensor, mask: Tensor) -> Tensor:
        mf = mask.to(dtype=x.dtype).unsqueeze(-1)
        return (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)

    @staticmethod
    def _last_valid(x: Tensor, valid_mask: Tensor) -> Tensor:
        idx = (valid_mask.sum(dim=1) - 1).clamp(min=0)
        return x[torch.arange(x.shape[0], device=x.device), idx]

    def forward(
        self,
        ids: Tensor,
        valid_mask: Tensor,
        s1_mask: Tensor,
        s2_mask: Tensor,
        *,
        details: bool = False,
    ) -> tuple:
        bb = self.backbone
        av, has_reset, invalid, inv_valid_tokens = _analyze_valid_mask(
            valid_mask, bb.token_embedding.weight.dtype, all_valid_hint=None
        )
        raw_emb = bb._embed_raw(ids, valid_mask, all_valid=av, invalid_mask=invalid)
        rl = raw_emb.new_zeros(())
        st_e = None

        if bb.embed_quant is not None:
            assert bb.embed_out is not None
            s_e, e_ev, st_e = bb.embed_quant(raw_emb, valid_mask, diagnostics=details, all_valid=av, invalid_mask=invalid)
            if e_ev is not None:
                rl = rl + rate_loss(
                    e_ev, valid_mask, all_valid=av, inv_valid_tokens=inv_valid_tokens, events_already_masked=True
                )
            x = bb.embed_out(s_e)
            if not av:
                assert invalid is not None
                x = x.masked_fill(invalid, 0.0)
        else:
            x = stdnorm_last(raw_emb, None if av else valid_mask)

        block_stats: list[dict] = []
        v_first: Tensor | None = None
        for idx, blk in enumerate(bb.blocks):
            x, brl, bst, _, v_raw = blk.forward_with_cache(
                x,
                valid_mask,
                diagnostics=details,
                v_first=(None if idx == 0 else v_first),
                state=None,
                all_valid=av,
                has_reset=has_reset,
                invalid_mask=invalid,
                inv_valid_tokens=inv_valid_tokens,
            )
            if idx == 0:
                v_first = v_raw
            rl = rl + brl
            if details and bst is not None:
                block_stats.append(bst)

        deep, d_ev, st_d = bb.deep_quant(x, valid_mask, diagnostics=details, all_valid=av, invalid_mask=invalid)
        if d_ev is not None:
            rl = rl + rate_loss(
                d_ev, valid_mask, all_valid=av, inv_valid_tokens=inv_valid_tokens, events_already_masked=True
            )

        last_h = self._last_valid(deep, valid_mask)
        if self.is_pair:
            feat = torch.cat([self._masked_mean(deep, s1_mask), self._masked_mean(deep, s2_mask), last_h], dim=-1)
        else:
            feat = torch.cat([self._masked_mean(deep, valid_mask), last_h], dim=-1)
        out = self.head(self.drop(feat))

        if details:
            return out, rl, {"embed": st_e, "blocks": block_stats, "deep": st_d}
        return out, rl


def load_pretrained_backbone(ckpt_path: Path, *, n_layers: int = 8, width: int = 256, heads: int = 4, ff_width: int = 512) -> tuple[PolarRWKV7LM, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    bb = PolarRWKV7LM(
        vocab_size=VOCAB_SIZE,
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
        use_v_first=cfg.get("use_v_first", True),
        use_out_gate=cfg.get("use_out_gate", True),
        depth_scaled_init=cfg.get("depth_scaled_init", True),
        seed=int(ck.get("seed", 0)),
    )
    bb.load_state_dict(ck["best_model"], strict=True)
    # Freeze unused lm_head so it carries zero gradient overhead
    for p in bb.lm_head.parameters():
        p.requires_grad_(False)
    return bb, cfg


def make_finetune_optimizer(
    model: PolarRWKV7ByteGLUE,
    *,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name.startswith("head.")
        no_wd = (
            p.ndim <= 1
            or "rho" in name
            or "center_bias" in name
            or name.endswith(".w_base")
            or name.endswith(".a_base")
            or name.endswith(".bonus")
            or name.endswith(".out_gain")
        )
        if is_head:
            (hd_no_decay if no_wd else hd_decay).append(p)
        else:
            (bb_no_decay if no_wd else bb_decay).append(p)

    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": backbone_lr, "base_lr": backbone_lr, "weight_decay": weight_decay})
    if bb_no_decay:
        groups.append({"params": bb_no_decay, "lr": backbone_lr, "base_lr": backbone_lr, "weight_decay": 0.0})
    if hd_decay:
        groups.append({"params": hd_decay, "lr": head_lr, "base_lr": head_lr, "weight_decay": weight_decay})
    if hd_no_decay:
        groups.append({"params": hd_no_decay, "lr": head_lr, "base_lr": head_lr, "weight_decay": 0.0})
    all_cuda = all(p.is_cuda for g in groups for p in g["params"])
    return torch.optim.AdamW(groups, lr=backbone_lr, fused=all_cuda)


def _trim_glue_batch(tok: Tensor, vm: Tensor, s1m: Tensor, s2m: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    max_l = max(1, int(vm.sum(dim=1).max().item()))
    if max_l < tok.shape[1]:
        return tok[:, :max_l], vm[:, :max_l], s1m[:, :max_l], s2m[:, :max_l]
    return tok, vm, s1m, s2m


@torch.no_grad()
def evaluate_glue_split(
    model: PolarRWKV7ByteGLUE,
    task: str,
    split: ByteGLUESplit,
    device: torch.device,
    *,
    batch_size: int = 32,
    collect_details: bool = False,
    detail_batches: int = 2,
) -> dict:
    model.eval()
    n = len(split.labels)
    # Length-sorted batching eliminates wasted padding without changing outputs
    lens = split.valid_mask.sum(dim=1)
    order = torch.argsort(lens, stable=True)
    outs_sorted = torch.empty((n, model.num_outputs), dtype=torch.float32)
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

    n_batches = (n + batch_size - 1) // batch_size
    # Sample detail batches from the middle (representative sequence lengths, avoids shortest/longest extremes)
    det_start = max(0, (n_batches - detail_batches) // 2)

    for b_idx, s in enumerate(range(0, n, batch_size)):
        e = min(s + batch_size, n)
        idx = order[s:e]
        tok = split.tokens[idx].to(device)
        vm = split.valid_mask[idx].to(device)
        s1m = split.s1_mask[idx].to(device)
        s2m = split.s2_mask[idx].to(device)
        tok, vm, s1m, s2m = _trim_glue_batch(tok, vm, s1m, s2m)
        want_det = collect_details and (det_start <= b_idx < det_start + detail_batches)
        if want_det:
            out, _, stats = model(tok, vm, s1m, s2m, details=True)
        else:
            out, _ = model(tok, vm, s1m, s2m, details=False)
            stats = None
        outs_sorted[s:e] = out.cpu()

        if want_det and stats is not None:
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

    all_out = torch.empty_like(outs_sorted)
    all_out[order] = outs_sorted
    res = compute_task_metrics(task, all_out, split.labels)
    res["n"] = n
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
        res["sites"] = sites
        res["ac_per_syn"] = compute_long_lm_ac_per_syn(model.backbone, sites)
        res["wkv_layers"] = wkv_layers
    return res


def run_glue_task_arm(
    task: str,
    arm_name: str,
    ckpt_path: Path,
    tr_split: ByteGLUESplit,
    dev_splits: dict[str, ByteGLUESplit],
    *,
    seed: int,
    backbone_lr: float,
    head_lr: float,
    rate_lambda: float,
    step_override: int,
    device: torch.device,
    save_ckpt_path: Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    spec = TASK_SPECS[task]
    max_steps = step_override if step_override > 0 else spec.max_steps
    eval_every = min(spec.eval_every, max_steps)

    backbone, bb_cfg = load_pretrained_backbone(ckpt_path)
    model = PolarRWKV7ByteGLUE(
        backbone,
        is_pair=spec.is_pair,
        num_outputs=spec.num_outputs,
        dropout=spec.dropout,
        head_seed=seed * 1009 + sum(ord(c) for c in task),
    ).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = make_finetune_optimizer(model, backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=spec.weight_decay)
    warmup = max(1, int(round(0.10 * max_steps)))
    n_tr = len(tr_split.labels)
    gen = torch.Generator(device="cpu").manual_seed(seed * 10007 + sum(ord(c) * (i + 1) for i, c in enumerate(task)))

    bs = spec.batch_size
    ga = spec.grad_accum
    mb = bs // ga
    eval_bs = 32 if spec.is_pair else 64

    # Deterministic length-bucketed epoch batch iterator (cuts padding waste ~2x without bias)
    tr_lens = tr_split.valid_mask.sum(dim=1)
    batch_queue: list[Tensor] = []

    def _refill_epoch_batches() -> None:
        perm = torch.randperm(n_tr, generator=gen)
        pool_sz = bs * 16
        batches: list[Tensor] = []
        for p0 in range(0, n_tr, pool_sz):
            chunk = perm[p0 : p0 + pool_sz]
            # Sort within pool by length so microbatches have tightly matched lengths
            sub_ord = torch.argsort(tr_lens[chunk], stable=True)
            chunk_sorted = chunk[sub_ord]
            for b0 in range(0, len(chunk_sorted) - bs + 1, bs):
                batches.append(chunk_sorted[b0 : b0 + bs])
        b_perm = torch.randperm(len(batches), generator=gen).tolist()
        batch_queue.extend(batches[i] for i in b_perm)

    def next_batch_indices() -> Tensor:
        if not batch_queue:
            _refill_epoch_batches()
        return batch_queue.pop()

    # Deterministic subsampled dev split for mid-training checkpoint selection when dev > 4,000 (QQP 40k / MNLI 19.6k);
    # final best_dev always evaluates 100% of official dev splits.
    mid_dev_splits: dict[str, ByteGLUESplit] = {}
    for dk, dsplit in dev_splits.items():
        if len(dsplit.labels) > 4000:
            sub_idx = torch.linspace(0, len(dsplit.labels) - 1, 4000, dtype=torch.long)
            mid_dev_splits[dk] = ByteGLUESplit(
                name=dsplit.name,
                tokens=dsplit.tokens[sub_idx],
                valid_mask=dsplit.valid_mask[sub_idx],
                s1_mask=dsplit.s1_mask[sub_idx],
                s2_mask=dsplit.s2_mask[sub_idx],
                labels=dsplit.labels[sub_idx],
            )
        else:
            mid_dev_splits[dk] = dsplit

    history: list[dict] = []
    best_score = -1e9
    best_step = 0
    best_state: dict[str, Tensor] | None = None
    last_loss = 0.0

    for step in range(1, max_steps + 1):
        model.train()
        if step <= warmup:
            scale = step / warmup
        else:
            prog = (step - warmup) / max(1, max_steps - warmup)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * scale

        idx_all = next_batch_indices()
        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for gi in range(ga):
            idx = idx_all[gi * mb : (gi + 1) * mb]
            tok = tr_split.tokens[idx].to(device)
            vm = tr_split.valid_mask[idx].to(device)
            s1m = tr_split.s1_mask[idx].to(device)
            s2m = tr_split.s2_mask[idx].to(device)
            y = tr_split.labels[idx].to(device)
            tok, vm, s1m, s2m = _trim_glue_batch(tok, vm, s1m, s2m)

            out, rl = model(tok, vm, s1m, s2m, details=False)
            if spec.is_regression:
                task_loss = F.mse_loss(out.squeeze(-1), y / 5.0)
            else:
                task_loss = F.cross_entropy(out, y)
            loss = (task_loss + rate_lambda * rl) / float(ga)
            loss.backward()
            loss_accum += float(task_loss.item()) / float(ga)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        last_loss = loss_accum

        if (eval_every > 0 and step % eval_every == 0) or step == max_steps:
            ev_map = {
                dk: evaluate_glue_split(model, task, dsplit, device, batch_size=eval_bs, collect_details=False)
                for dk, dsplit in mid_dev_splits.items()
            }
            if task == "mnli":
                cur_score = 0.5 * (ev_map["dev_matched"]["acc"] + ev_map["dev_mismatched"]["acc"])
            else:
                cur_score = ev_map["dev"]["primary"]
            history.append({"step": step, "train_loss": last_loss, "score": cur_score, "dev": ev_map})
            if cur_score > best_score:
                best_score = cur_score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    last_dev = history[-1]["dev"]
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if save_ckpt_path is not None:
            save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"task": task, "arm": arm_name, "seed": seed, "best_step": best_step, "best_model": best_state}, save_ckpt_path)

    # Full detailed eval on best checkpoint (sites + AC/syn + WKV-7 dynamics on first dev split)
    best_dev: dict[str, dict] = {}
    for di, (dk, dsplit) in enumerate(dev_splits.items()):
        best_dev[dk] = evaluate_glue_split(
            model, task, dsplit, device, batch_size=eval_bs, collect_details=(di == 0), detail_batches=2
        )
    if task == "mnli":
        best_primary = 0.5 * (best_dev["dev_matched"]["acc"] + best_dev["dev_mismatched"]["acc"])
    else:
        best_primary = best_dev["dev"]["primary"]

    elapsed = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    del model, opt, backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "task": task,
        "arm": arm_name,
        "pretrained_ckpt": str(ckpt_path),
        "backbone_config": bb_cfg,
        "seed": seed,
        "n_trainable_params": n_trainable,
        "n_train": n_tr,
        "max_steps": max_steps,
        "batch_size": bs,
        "grad_accum": ga,
        "backbone_lr": backbone_lr,
        "head_lr": head_lr,
        "dropout": spec.dropout,
        "weight_decay": spec.weight_decay,
        "best_step": best_step,
        "best_primary": best_primary,
        "primary_metric": spec.primary_metric,
        "train_loss_last": last_loss,
        "elapsed_s": elapsed,
        "peak_vram_mb": peak_vram_mb,
        "best_dev": best_dev,
        "last_dev": last_dev,
        "history": [{"step": h["step"], "train_loss": h["train_loss"], "score": h["score"]} for h in history],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PolarRWKV-7 Pretrained Byte-LM -> GLUE-8 Fine-Tuning Suite")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=list(ALL_GLUE8_TASKS), choices=list(ALL_GLUE8_TASKS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--spike-ckpt", type=Path, default=DEFAULT_CKPT_DIR / "seed0_rwkv7_L8_d256_T4_sq_goose.pt")
    parser.add_argument("--cont-ckpt", type=Path, default=DEFAULT_CKPT_DIR / "seed0_rwkv7_L8_d256_cont_goose.pt")
    parser.add_argument("--backbone-lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1.5e-3)
    parser.add_argument("--rate-lambda", type=float, default=0.50)
    parser.add_argument("--step-override", type=int, default=0, help="Override max_steps for smoke tests")
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    arms = [
        ("rwkv7:L8_d256_T4_sq_goose", args.spike_ckpt),
        ("rwkv7:L8_d256_cont_goose", args.cont_ckpt),
    ]
    for _, cp in arms:
        if not cp.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {cp}")

    pkg_dir = Path(__file__).resolve().parent
    code_hashes = {
        fn: hashlib.sha256((pkg_dir / fn).read_bytes()).hexdigest()
        for fn in ("quantizer.py", "wkv7.py", "model.py", "train_glue.py")
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    units_dir = args.output_dir / "units_glue8"
    units_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_all = time.perf_counter()

    for task in args.tasks:
        tr_split, dev_splits = load_glue_task(task)
        print(
            f"\n=== Task {task.upper()} | train={len(tr_split.labels):,} (maxL={tr_split.tokens.shape[1]}) "
            f"| dev={', '.join(f'{k}:{len(v.labels)}' for k, v in dev_splits.items())} ===",
            flush=True,
        )
        for seed in args.seeds:
            for arm_name, ckpt_path in arms:
                unit_path = units_dir / f"{task}_seed{seed}_{_safe_arm_filename(arm_name)}.json"
                if unit_path.exists() and args.step_override <= 0:
                    rec = json.loads(unit_path.read_text(encoding="utf-8"))
                    results.append(rec)
                    print(
                        f"  [cached] {task:<5} {arm_name:<25} {rec['primary_metric']}={rec['best_primary']*100:.2f}%",
                        flush=True,
                    )
                    continue

                save_p = (
                    args.output_dir / "checkpoints" / f"{task}_seed{seed}_{_safe_arm_filename(arm_name)}.pt"
                    if args.save_ckpt
                    else None
                )
                rec = run_glue_task_arm(
                    task,
                    arm_name,
                    ckpt_path,
                    tr_split,
                    dev_splits,
                    seed=seed,
                    backbone_lr=args.backbone_lr,
                    head_lr=args.head_lr,
                    rate_lambda=args.rate_lambda,
                    step_override=args.step_override,
                    device=device,
                    save_ckpt_path=save_p,
                )
                if args.step_override <= 0:
                    _atomic_write_json(unit_path, rec)
                results.append(rec)

                first_dev = next(iter(rec["best_dev"].values()))
                ac_s = f"{first_dev['ac_per_syn']:.3f}" if first_dev.get("ac_per_syn") is not None else "FP32"
                extra = ""
                if task == "mnli":
                    extra = f" (m={rec['best_dev']['dev_matched']['acc']*100:.2f}%, mm={rec['best_dev']['dev_mismatched']['acc']*100:.2f}%)"
                elif task == "mrpc":
                    extra = f" (F1={first_dev['f1']*100:.2f}%, Acc={first_dev['acc']*100:.2f}%)"
                elif task == "qqp":
                    extra = f" (Acc={first_dev['acc']*100:.2f}%, F1={first_dev['f1']*100:.2f}%)"
                elif task == "stsb":
                    extra = f" (P={first_dev['pearson']*100:.2f}, S={first_dev['spearman']*100:.2f})"
                print(
                    f"  [seed {seed}] {task:<5} {arm_name:<25} best@{rec['best_step']:>4} "
                    f"{rec['primary_metric']}={rec['best_primary']*100:.2f}%{extra} "
                    f"AC/syn={ac_s} vram={rec['peak_vram_mb']:.0f}MB ({rec['elapsed_s']:.1f}s)",
                    flush=True,
                )

    # Compute macro GLUE average per arm over completed tasks
    macro_by_arm: dict[str, dict[str, float]] = {}
    for arm_name, _ in arms:
        arm_recs = [r for r in results if r["arm"] == arm_name]
        if arm_recs:
            macro_by_arm[arm_name] = {
                "n_tasks": len(arm_recs),
                "macro_avg": sum(r["best_primary"] for r in arm_recs) / len(arm_recs),
                "per_task": {r["task"]: r["best_primary"] for r in arm_recs},
            }

    summary = {
        "version": VERSION,
        "tasks": args.tasks,
        "seeds": args.seeds,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "rate_lambda": args.rate_lambda,
        "device": str(device),
        "elapsed_total_s": time.perf_counter() - t_all,
        "code_hashes": code_hashes,
        "macro_by_arm": macro_by_arm,
        "results": results,
    }
    seed_tag = "-".join(str(s) for s in args.seeds)
    summary_path = args.output_dir / f"summary_glue8_{len(args.tasks)}tasks_seeds{seed_tag}.json"
    _atomic_write_json(summary_path, summary)
    print(f"\nSaved summary to {summary_path} (SHA-256: {hashlib.sha256(summary_path.read_bytes()).hexdigest()})", flush=True)
    for arm_name, m in macro_by_arm.items():
        print(f"  GLUE Macro Avg ({m['n_tasks']} tasks) | {arm_name:<25}: {m['macro_avg']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
