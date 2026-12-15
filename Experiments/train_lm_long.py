"""Long-Context & Scale-Up Causal Byte LM Benchmark for PolarRWKV-7 (17-Author Gutenberg Corpus).

Strictly read-only on the local E1 corpus directory (verifies SHA-256 of every stripped
novel body against ``manifest.json``, reusing the exact 11 train / 3 internal_val /
3 sealed heldout_test author-disjoint split).

Evaluates every arm on THREE complementary causal LM protocols:
  1. Exact frozen E1 ``L=64`` windows (head-to-head apples-to-apples against archived L=4 d=128
     9-arm Byte LM Pareto table and all-spiking Transformer v3 champion 1.7226).
  2. In-distribution non-overlapping ``L=seq_len`` (e.g. ``L=256``) windows across all novels.
  3. True streaming O(1)-state ``L=4096`` extrapolation (16x beyond L=256 training window),
     passing ``state`` across consecutive chunks and reporting per-distance-bucket NLL
     ([0,64), [64,256), [256,512), [512,1024), [1024,2048), [2048,4096)) plus chunk-wise
     state Frobenius/max norms to verify bounded long-horizon spiking recurrence.
  4. Real autoregressive ``generate()`` continuation samples & zero-sync O(1) decode throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch import Tensor
from torch.nn import functional as F

from Benchmarks.ByteLM import (
    BOS_ID,
    BYTE_OFFSET,
    CORPUS_SPECS,
    EOS_ID,
    VOCAB_SIZE,
    ByteLMSplit,
    E1Data,
    prepare_corpus,
    strip_gutenberg,
)
from Benchmarks.IO import DEFAULT_DATA_DIR, _atomic_write_json, _safe_arm_filename
from Benchmarks.Sources import source_hashes
from PolarRWKV.v1.model import PolarRWKV7LM

from .budget import budget_arm, budget_protocol, build_lm
from .train_lm import (
    GradedAudit, evaluate_rwkv, make_rwkv_optimizer, spot_configs, synapse_weights,
)

VERSION = "polarrwkv7-long-byte-lm-v1"

STREAM_BUCKETS: tuple[tuple[int, int, str], ...] = (
    (0, 64, "0_64"),
    (64, 256, "64_256"),
    (256, 512, "256_512"),
    (512, 1024, "512_1024"),
    (1024, 2048, "1024_2048"),
    (2048, 4096, "2048_4096"),
)

GEN_PROMPTS: tuple[tuple[str, str], ...] = (
    ("sherlock", "To Sherlock Holmes she is always the woman. I have seldom heard him mention her under any other name."),
    ("dorian", "The studio was filled with the rich odour of roses, and when the light summer wind stirred amidst the trees"),
    ("war_worlds", "No one would have believed in the last years of the nineteenth century that this world was being watched"),
)


def encode_text_ids(text: str, *, add_bos: bool = True) -> list[int]:
    raw = text.encode("utf-8")
    ids = [b + BYTE_OFFSET for b in raw]
    return ([BOS_ID] + ids) if add_bos else ids


def decode_token_ids(ids: list[int]) -> str:
    raw = bytearray()
    for t in ids:
        if BYTE_OFFSET <= t < BYTE_OFFSET + 256:
            raw.append(t - BYTE_OFFSET)
        elif t == EOS_ID:
            break
    return bytes(raw).decode("utf-8", errors="replace")


def load_gutenberg_streams(data_dir: Path = DEFAULT_DATA_DIR, *, load_test: bool = True) -> dict[str, list[tuple[str, Tensor]]]:
    """Load exact author-disjoint byte token streams from ``e1_gutenberg/raw`` with SHA-256 verification."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Gutenberg manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha = {w["work_id"]: w["body_sha256"] for w in manifest["works"]}

    streams: dict[str, list[tuple[str, Tensor]]] = {"train": [], "internal_val": [], "heldout_test": []}
    for split_name, work_id, _, _ in CORPUS_SPECS:
        if split_name == "heldout_test" and not load_test:
            continue
        raw_path = data_dir / "raw" / f"{work_id}.txt"
        if not raw_path.is_file():
            raise FileNotFoundError(f"Raw corpus file missing: {raw_path}")
        body = strip_gutenberg(raw_path.read_text(encoding="utf-8", errors="replace"))
        body_bytes = body.encode("utf-8")
        got_sha = hashlib.sha256(body_bytes).hexdigest()
        if work_id in expected_sha and got_sha != expected_sha[work_id]:
            raise ValueError(f"Body SHA-256 mismatch for {work_id}: {got_sha} != {expected_sha[work_id]}")
        seq = [BOS_ID] + [b + BYTE_OFFSET for b in body_bytes] + [EOS_ID]
        streams[split_name].append((work_id, torch.tensor(seq, dtype=torch.int64)))
    return streams


def build_non_overlapping_blocks(docs: list[tuple[str, Tensor]], seq_len: int) -> tuple[Tensor, Tensor]:
    """Slice each novel into non-overlapping contiguous ``(inputs, targets)`` of length ``seq_len``."""
    inps, tgts = [], []
    for _, stream in docs:
        n_tok = len(stream) - 1
        n_blk = n_tok // seq_len
        if n_blk <= 0:
            continue
        usable = n_blk * seq_len
        inps.append(stream[:usable].view(n_blk, seq_len))
        tgts.append(stream[1 : usable + 1].view(n_blk, seq_len))
    return torch.cat(inps, dim=0), torch.cat(tgts, dim=0)


def sample_random_batch(
    docs: list[tuple[str, Tensor]],
    weights: Tensor,
    batch_size: int,
    seq_len: int,
    gen: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Sample ``batch_size`` length-weighted random-offset contiguous chunks across train novels."""
    doc_ids = torch.multinomial(weights, batch_size, replacement=True, generator=gen)
    inps = torch.empty((batch_size, seq_len), dtype=torch.int64)
    tgts = torch.empty((batch_size, seq_len), dtype=torch.int64)
    for i in range(batch_size):
        stream = docs[int(doc_ids[i].item())][1]
        max_start = len(stream) - seq_len - 1
        st = int(torch.randint(0, max_start + 1, (1,), generator=gen).item())
        inps[i] = stream[st : st + seq_len]
        tgts[i] = stream[st + 1 : st + 1 + seq_len]
    return inps, tgts


def compute_long_lm_ac_per_syn(model: PolarRWKV7LM, sites: dict[str, dict]) -> float | None:
    """Compute exact synapse-weighted AC operations per synapse across all large linear GEMMs."""
    if not sites:
        return None
    syn = synapse_weights(model)
    tot_ac, tot_syn = 0.0, 0.0
    for k, s in syn.items():
        if s <= 0 or k not in sites:
            continue
        tot_ac += s * float(sites[k]["spike_count_mean"])
        tot_syn += s
    return (tot_ac / tot_syn) if tot_syn > 0 else None


def get_long_lm_arm_configs(arm_set: str, *, n_layers: int, width: int, site_rate_targets=None) -> list[dict]:
    tag = f"L{n_layers}_d{width}"
    if arm_set == "long_lm_k4_budget":
        return [{**budget_arm(site_rate_targets), "name": f"{tag}_spot:K4_budget_goose",
                 "use_v_first": True, "use_out_gate": True, "depth_scaled_init": True}]
    if site_rate_targets is not None:
        raise ValueError("--site-rate-targets requires long_lm_k4_budget")
    if arm_set == "long_lm_spot":
        return [
            {**cfg, "name": f"{tag}_{cfg['name']}_goose", "use_v_first": True,
             "use_out_gate": True, "depth_scaled_init": True}
            for cfg in spot_configs()
        ]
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
        "use_v_first": True,
        "use_out_gate": True,
        "depth_scaled_init": True,
    }
    base_cont = {
        "mode": "continuous",
        "embed_mode": "continuous",
        "use_delta": True,
        "surrogate": "atan",
        "default_steps": 1,
        "use_v_first": True,
        "use_out_gate": True,
        "depth_scaled_init": True,
    }
    if arm_set == "long_lm_2arm":
        return [
            {**base_spike, "name": f"rwkv7:{tag}_T4_sq_goose"},
            {**base_cont, "name": f"rwkv7:{tag}_cont_goose"},
        ]
    if arm_set == "long_lm_spike_only":
        return [{**base_spike, "name": f"rwkv7:{tag}_T4_sq_goose"}]
    raise ValueError(f"unknown arm_set: {arm_set!r}")


@torch.no_grad()
def evaluate_blocks(
    model: PolarRWKV7LM,
    inps: Tensor,
    tgts: Tensor,
    device: torch.device,
    *,
    batch_size: int = 32,
    collect_details: bool = False,
    detail_batches: int = 4,
) -> dict:
    """Evaluate non-overlapping ``L=seq_len`` blocks with optional site & WKV-7 diagnostics.

    When ``collect_details=True``, only the first ``detail_batches`` batches run the
    diagnostic-instrumented forward path (already >=32k tokens / 8M+ channel-tokens),
    keeping full-corpus NLL/Acc evaluation on the fast Batched-WY path.
    """
    model.eval()
    n, seq_len = inps.shape
    loss_sum, correct, cnt = 0.0, 0, 0
    site_acc: dict[str, list[float]] = {}
    audit = GradedAudit()
    wkv_acc: dict[int, dict[str, float]] = {}

    def add_site(key: str, d: dict[str, float] | None) -> None:
        if d is None or "events" not in d:
            return
        audit.add(key, d)
        acc = site_acc.setdefault(key, [0.0, 0.0, 0.0, 0.0, 1.0])
        acc[0] += d["events"]
        acc[1] += d["neg"]
        acc[2] += d["denom"]
        acc[3] += d.get("nz", d["events"])
        acc[4] = d.get("steps", 1.0)

    for b_idx, s in enumerate(range(0, n, batch_size)):
        e = min(s + batch_size, n)
        x = inps[s:e].to(device)
        y = tgts[s:e].to(device)
        vm = torch.ones((e - s, seq_len), dtype=torch.bool, device=device)
        want_det = collect_details and (b_idx < detail_batches)
        if want_det:
            logits, _, stats = model(x, vm, details=True, all_valid=True)
        else:
            logits, _ = model(x, vm, details=False, all_valid=True)
            stats = None
        loss_sum += float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), reduction="sum").item())
        correct += int((logits.argmax(dim=-1) == y).sum().item())
        cnt += y.numel()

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

    nll = loss_sum / max(cnt, 1)
    out: dict = {
        "n_blocks": n,
        "seq_len": seq_len,
        "n_tokens": cnt,
        "nll": nll,
        "bpb": nll / math.log(2.0),
        "ppl": math.exp(min(nll, 20.0)),
        "acc": correct / max(cnt, 1),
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
        out.update(audit.finish(model, sites, {k: acc[2] for k, acc in site_acc.items()}))
        if not audit.levels:
            out["ac_per_syn"] = compute_long_lm_ac_per_syn(model, sites)
        out["wkv_layers"] = wkv_layers
    return out


@torch.no_grad()
def evaluate_streaming_long(
    model: PolarRWKV7LM,
    docs: list[tuple[str, Tensor]],
    device: torch.device,
    *,
    stream_len: int = 4096,
    chunk_len: int = 256,
    batch_size: int = 16,
) -> dict:
    """Evaluate exact O(1)-state streaming carry-over across 4,096-byte passages (16x extrapolation).

    Slices each novel into non-overlapping ``stream_len`` segments and streams them chunk-by-chunk
    (``chunk_len`` bytes per forward pass) passing ``state`` across chunks. Reports overall NLL/BPB/Acc,
    per-distance-bucket NLL/Acc, and chunk-wise state Frobenius/abs-max norms to prove zero drift.
    """
    model.eval()
    assert stream_len % chunk_len == 0
    n_chunks = stream_len // chunk_len
    inps, tgts = build_non_overlapping_blocks(docs, stream_len)
    n = len(inps)

    bucket_loss = [0.0] * len(STREAM_BUCKETS)
    bucket_corr = [0] * len(STREAM_BUCKETS)
    bucket_cnt = [0] * len(STREAM_BUCKETS)
    chunk_smax = [0.0] * n_chunks
    chunk_sfrob_sum = [0.0] * n_chunks
    n_batches = 0

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bs = e - s
        n_batches += 1
        state = None
        vm = torch.ones((bs, chunk_len), dtype=torch.bool, device=device)

        for ci in range(n_chunks):
            c0 = ci * chunk_len
            c1 = c0 + chunk_len
            x = inps[s:e, c0:c1].to(device)
            y = tgts[s:e, c0:c1].to(device)
            logits, _, state = model(x, vm, state=state, return_state=True, all_valid=True)

            # Per-position CE loss [bs, chunk_len]
            tok_loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), reduction="none").view(bs, chunk_len)
            tok_corr = (logits.argmax(dim=-1) == y).to(torch.int64)

            for bi, (lo, hi, _) in enumerate(STREAM_BUCKETS):
                ov_l = max(c0, lo)
                ov_r = min(c1, hi)
                if ov_r > ov_l:
                    sl = slice(ov_l - c0, ov_r - c0)
                    bucket_loss[bi] += float(tok_loss[:, sl].sum().item())
                    bucket_corr[bi] += int(tok_corr[:, sl].sum().item())
                    bucket_cnt[bi] += bs * (ov_r - ov_l)

            # Track state health at end of chunk ci across all layers
            assert state is not None
            max_abs = 0.0
            frob_mean = 0.0
            for blk_st in state["blocks"]:
                st_t = blk_st["wkv"]["wkv"]
                if st_t is not None:
                    max_abs = max(max_abs, float(st_t.abs().max().item()))
                    frob_mean += float(st_t.norm(dim=(-2, -1)).mean().item())
            frob_mean /= max(len(state["blocks"]), 1)
            chunk_smax[ci] = max(chunk_smax[ci], max_abs)
            chunk_sfrob_sum[ci] += frob_mean

    tot_loss = sum(bucket_loss)
    tot_corr = sum(bucket_corr)
    tot_cnt = sum(bucket_cnt)
    tot_nll = tot_loss / max(tot_cnt, 1)

    buckets_out = {}
    for bi, (_, _, name) in enumerate(STREAM_BUCKETS):
        bnll = bucket_loss[bi] / max(bucket_cnt[bi], 1)
        buckets_out[name] = {
            "n_tokens": bucket_cnt[bi],
            "nll": bnll,
            "bpb": bnll / math.log(2.0),
            "ppl": math.exp(min(bnll, 20.0)),
            "acc": bucket_corr[bi] / max(bucket_cnt[bi], 1),
        }

    return {
        "n_streams": n,
        "stream_len": stream_len,
        "chunk_len": chunk_len,
        "n_tokens": tot_cnt,
        "nll": tot_nll,
        "bpb": tot_nll / math.log(2.0),
        "ppl": math.exp(min(tot_nll, 20.0)),
        "acc": tot_corr / max(tot_cnt, 1),
        "buckets": buckets_out,
        "chunk_state_abs_max": [round(x, 3) for x in chunk_smax],
        "chunk_state_frob_mean": [round(x / max(n_batches, 1), 3) for x in chunk_sfrob_sum],
    }


@torch.no_grad()
def benchmark_generation(
    model: PolarRWKV7LM,
    device: torch.device,
    *,
    max_new_tokens: int = 256,
) -> dict:
    """Generate actual English continuations & benchmark zero-sync O(1) decode throughput."""
    model.eval()
    samples = []
    # Warmup 16 tokens for accurate decode timing
    warm_ids = torch.tensor([encode_text_ids(GEN_PROMPTS[0][1])], dtype=torch.long, device=device)
    _ = model.generate(warm_ids, 16, greedy=True)

    decode_ms_list = []
    for key, prompt_txt in GEN_PROMPTS:
        p_ids = torch.tensor([encode_text_ids(prompt_txt)], dtype=torch.long, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_greedy = model.generate(p_ids, max_new_tokens, greedy=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        decode_ms_list.append(dt_ms / max_new_tokens)

        gen = torch.Generator(device=device).manual_seed(2026)
        out_samp = model.generate(p_ids, max_new_tokens, temperature=0.8, top_k=40, greedy=False, generator=gen)
        plen = p_ids.shape[1]
        samples.append(
            {
                "key": key,
                "prompt": prompt_txt,
                "greedy": decode_token_ids(out_greedy[0, plen:].tolist()),
                "sampled_t08_k40": decode_token_ids(out_samp[0, plen:].tolist()),
            }
        )
    ms_per_tok = sum(decode_ms_list) / max(len(decode_ms_list), 1)
    return {
        "max_new_tokens": max_new_tokens,
        "ms_per_token": ms_per_tok,
        "tokens_per_sec": 1000.0 / max(ms_per_tok, 1e-6),
        "samples": samples,
    }


def run_long_lm_arm(
    cfg: dict,
    streams: dict[str, list[tuple[str, Tensor]]],
    e1_data,
    *,
    seed: int,
    n_layers: int,
    width: int,
    heads: int,
    ff_width: int,
    seq_len: int,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    eval_every: int,
    calib_blocks: int,
    lr: float,
    weight_decay: float,
    rate_lambda: float,
    eval_test: bool,
    device: torch.device,
    ckpt_path: Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = build_lm(cfg, vocab_size=VOCAB_SIZE, n_layers=n_layers,
                     width=width, heads=heads, ff_width=ff_width, seed=seed).to(device)

    train_docs = streams["train"]
    train_weights = torch.tensor([max(1, len(s) - seq_len - 1) for _, s in train_docs], dtype=torch.float32)
    val_inps, val_tgts = build_non_overlapping_blocks(streams["internal_val"], seq_len)

    # Calibrate on deterministic train blocks of length seq_len
    ts_phase = time.perf_counter()
    cal_gen = torch.Generator(device="cpu").manual_seed(seed * 1009 + 777)
    cal_inps, cal_tgts = sample_random_batch(train_docs, train_weights, calib_blocks, seq_len, cal_gen)
    cal_vm = torch.ones_like(cal_inps, dtype=torch.bool)
    cal_split = ByteLMSplit(
        name="cal",
        inputs=cal_inps,
        targets=cal_tgts,
        valid_mask=cal_vm,
        target_mask=cal_vm,
        work_names=("cal",),
        work_window_counts=(calib_blocks,),
    )
    model.calibrate(cal_split, max_windows=calib_blocks, batch_size=max(1, batch_size // max(1, grad_accum)))
    print(f"  [{cfg['name']}] calib done ({time.perf_counter() - ts_phase:.1f}s)", flush=True)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = make_rwkv_optimizer(model, lr=lr, weight_decay=weight_decay)
    warmup = min(300, max(1, max_steps // 10))
    gen = torch.Generator(device="cpu").manual_seed(seed * 10007 + 202603)

    history: list[dict] = []
    best_nll, best_step = float("inf"), 0
    best_state: dict[str, Tensor] | None = None
    train_loss_last, grad_norm_last = 0.0, 0.0
    ga = max(1, int(grad_accum))
    if batch_size % ga != 0:
        raise ValueError(f"batch_size ({batch_size}) must be divisible by grad_accum ({ga})")
    mb = batch_size // ga
    vm_mb = torch.ones((mb, seq_len), dtype=torch.bool, device=device)

    # Deterministic mid-training validation subset (262k bytes) for fast checkpoint selection; full 100% eval at end
    val_sub_n = min(len(val_inps), 1024)
    val_sub_idx = torch.linspace(0, len(val_inps) - 1, val_sub_n, dtype=torch.long)
    val_sub_inps = val_inps[val_sub_idx]
    val_sub_tgts = val_tgts[val_sub_idx]
    eval_bs = 32 if seq_len >= 256 else 64
    ts_train = time.perf_counter()

    for step in range(1, max_steps + 1):
        model.train()
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, max_steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        b_inps, b_tgts = sample_random_batch(train_docs, train_weights, batch_size, seq_len, gen)
        opt.zero_grad(set_to_none=True)
        ce_accum = 0.0
        for gi in range(ga):
            x = b_inps[gi * mb : (gi + 1) * mb].to(device)
            y = b_tgts[gi * mb : (gi + 1) * mb].to(device)
            logits, rl = model(x, vm_mb, all_valid=True)
            ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
            loss = (ce + rate_lambda * rl) / float(ga)
            loss.backward()
            ce_accum += float(ce.item()) / float(ga)

        grad_norm_last = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
        opt.step()
        train_loss_last = ce_accum

        if (eval_every > 0 and step % eval_every == 0) or step == max_steps:
            ev = evaluate_blocks(model, val_sub_inps, val_sub_tgts, device, batch_size=eval_bs, collect_details=False)
            history.append(
                {
                    "step": step,
                    "train_nll": train_loss_last,
                    "val_nll": ev["nll"],
                    "val_bpb": ev["bpb"],
                    "val_ppl": ev["ppl"],
                    "val_acc": ev["acc"],
                }
            )
            if "site_rate_targets" in cfg:
                print(f"  [{cfg['name']}] step {step}/{max_steps} val_nll={ev['nll']:.5f} "
                      f"elapsed={time.perf_counter() - ts_train:.1f}s", flush=True)
            if ev["nll"] < best_nll:
                best_nll = ev["nll"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(f"  [{cfg['name']}] train {max_steps} steps done ({time.perf_counter() - ts_train:.1f}s, best@{best_step})", flush=True)
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg, "seed": seed, "best_step": best_step, "best_model": best_state}, ckpt_path)

    # Full 3-protocol evaluation on best validation checkpoint
    ts_e = time.perf_counter()
    val_256 = evaluate_blocks(model, val_inps, val_tgts, device, batch_size=eval_bs, collect_details=True)
    print(f"  [{cfg['name']}] val_256={val_256['nll']:.4f} ({time.perf_counter() - ts_e:.1f}s)", flush=True)
    ts_e = time.perf_counter()
    val_e1_64 = evaluate_rwkv(model, e1_data.internal_val, device, collect_details=False)
    print(f"  [{cfg['name']}] val_e1_64={val_e1_64['nll']:.4f} ({time.perf_counter() - ts_e:.1f}s)", flush=True)
    ts_e = time.perf_counter()
    val_stream_4096 = evaluate_streaming_long(
        model, streams["internal_val"], device, stream_len=4096, chunk_len=seq_len, batch_size=32
    )
    print(f"  [{cfg['name']}] val_stream_4k={val_stream_4096['nll']:.4f} ({time.perf_counter() - ts_e:.1f}s)", flush=True)

    test_256 = None
    test_e1_64 = None
    test_stream_4096 = None
    if eval_test:
        ts_e = time.perf_counter()
        te_inps, te_tgts = build_non_overlapping_blocks(streams["heldout_test"], seq_len)
        test_256 = evaluate_blocks(model, te_inps, te_tgts, device, batch_size=eval_bs, collect_details=False)
        test_e1_64 = evaluate_rwkv(model, e1_data.heldout_test, device, collect_details=False)
        test_stream_4096 = evaluate_streaming_long(
            model, streams["heldout_test"], device, stream_len=4096, chunk_len=seq_len, batch_size=32
        )
        print(f"  [{cfg['name']}] test eval done ({time.perf_counter() - ts_e:.1f}s)", flush=True)

    ts_e = time.perf_counter()
    gen_bench = benchmark_generation(model, device, max_new_tokens=256)
    print(f"  [{cfg['name']}] gen bench done ({time.perf_counter() - ts_e:.1f}s, {gen_bench['tokens_per_sec']:.1f} tok/s)", flush=True)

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
        "seq_len": seq_len,
        "vocab_size": VOCAB_SIZE,
        "n_params": n_params,
        "max_steps": max_steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "weight_decay": weight_decay,
        "best_step": best_step,
        "train_loss_last": train_loss_last,
        "grad_norm_last": grad_norm_last,
        "elapsed_s": elapsed,
        "peak_vram_mb": peak_vram_mb,
        "history": history,
        "val_ctx": val_256,
        "val_e1_64": val_e1_64,
        "val_stream_4096": val_stream_4096,
        "test_ctx": test_256,
        "test_e1_64": test_e1_64,
        "test_stream_4096": test_stream_4096,
        "generation": gen_bench,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PolarRWKV-7 Long-Context & Scale-Up Causal Byte LM Benchmark")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm-set", default="long_lm_2arm",
                        choices=("long_lm_2arm", "long_lm_spike_only", "long_lm_spot", "long_lm_k4_budget"))
    parser.add_argument("--site-rate-targets", type=json.loads, help='K4_budget overrides as JSON, e.g. {"v":0.48}')
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff-width", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--calib-blocks", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--rate-lambda", type=float, default=0.50)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    streams = load_gutenberg_streams(args.data_dir, load_test=args.eval_test)
    e1_data = prepare_corpus(args.data_dir, load_test=args.eval_test)
    arms = get_long_lm_arm_configs(args.arm_set, n_layers=args.n_layers, width=args.width,
                                   site_rate_targets=args.site_rate_targets)

    code_hashes = source_hashes("Experiments/train_lm.py", "Experiments/train_lm_long.py")

    protocol = None
    if args.arm_set == "long_lm_k4_budget":
        for filename in ("manifest.json", f"e1_windows_test{int(args.eval_test)}.pt"):
            code_hashes[filename] = hashlib.sha256((args.data_dir / filename).read_bytes()).hexdigest()
        protocol = budget_protocol(args, arms, code_hashes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    units_dir = args.output_dir / f"units_{args.arm_set}_L{args.n_layers}_d{args.width}_ctx{args.seq_len}_s{args.max_steps}"
    units_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_all = time.perf_counter()

    for seed in args.seeds:
        for cfg in arms:
            unit_path = units_dir / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.json"
            if unit_path.exists():
                rec = json.loads(unit_path.read_text(encoding="utf-8"))
                if (not args.eval_test) or (rec.get("test_stream_4096") is not None):
                    results.append(rec)
                    print(f"[seed {seed}] {cfg['name']:<24} [cached] val_ctx={rec['val_ctx']['nll']:.4f}", flush=True)
                    continue

            ckpt_path = (
                args.output_dir / "checkpoints" / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.pt"
                if args.save_ckpt
                else None
            )
            rec = run_long_lm_arm(
                cfg,
                streams,
                e1_data,
                seed=seed,
                n_layers=args.n_layers,
                width=args.width,
                heads=args.heads,
                ff_width=args.ff_width,
                seq_len=args.seq_len,
                max_steps=args.max_steps,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                eval_every=args.eval_every,
                calib_blocks=args.calib_blocks,
                lr=args.lr,
                weight_decay=args.weight_decay,
                rate_lambda=args.rate_lambda,
                eval_test=args.eval_test,
                device=device,
                ckpt_path=ckpt_path,
            )
            _atomic_write_json(unit_path, rec)
            results.append(rec)

            vc = rec["val_ctx"]
            vs = rec["val_stream_4096"]
            ve = rec["val_e1_64"]
            ac_s = f"{vc['ac_per_syn']:.3f}" if vc.get("ac_per_syn") is not None else "FP32"
            cost = f"Shift-AC/syn={vc['graded']['shift_add_per_syn']:.3f}" if cfg["mode"] == "spot" else f"AC/syn={ac_s}"
            te_s = ""
            if rec.get("test_stream_4096") is not None:
                te = rec["test_e1_64"]
                tc = rec["test_ctx"]
                ts = rec["test_stream_4096"]
                te_s = (
                    f" | TEST E1(64)={te['nll']:.4f}({te['acc']*100:.2f}%) "
                    f"L256={tc['nll']:.4f} STREAM4K={ts['nll']:.4f} "
                    f"[0-64:{ts['buckets']['0_64']['nll']:.3f} -> 2K-4K:{ts['buckets']['2048_4096']['nll']:.3f}]"
                )
            print(
                f"[seed {seed}] {cfg['name']:<24} params={rec['n_params']:,} best@{rec['best_step']:>4} "
                f"VAL E1(64)={ve['nll']:.4f} L256={vc['nll']:.4f} STREAM4K={vs['nll']:.4f} "
                f"{cost} dec={rec['generation']['tokens_per_sec']:.0f}tok/s{te_s} ({rec['elapsed_s']:.1f}s)",
                flush=True,
            )

    summary = {
        "version": VERSION,
        **({"protocol": protocol} if protocol else {}),
        "arm_set": args.arm_set,
        "seeds": args.seeds,
        "n_layers": args.n_layers,
        "width": args.width,
        "heads": args.heads,
        "ff_width": args.ff_width,
        "seq_len": args.seq_len,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "rate_lambda": args.rate_lambda,
        "eval_test": args.eval_test,
        "device": str(device),
        "elapsed_total_s": time.perf_counter() - t_all,
        "code_hashes": code_hashes,
        "results": results,
    }
    seed_tag = "-".join(str(s) for s in args.seeds)
    summary_path = (
        args.output_dir
        / f"summary_{args.arm_set}_L{args.n_layers}_d{args.width}_ctx{args.seq_len}_s{args.max_steps}_seeds{seed_tag}.json"
    )
    _atomic_write_json(summary_path, summary)
    print(f"Saved summary to {summary_path} (SHA-256: {hashlib.sha256(summary_path.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
