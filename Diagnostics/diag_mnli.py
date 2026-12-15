"""Post-hoc MultiNLI 1.0 architectural & task bottleneck diagnosis for PolarRWKV-7.

Strictly read-only on ``PolarAttention/data/multinli_1.0/`` and saved internal-val
checkpoints; NEVER opens held-out ``dev_matched`` or ``dev_mismatched``.

Decomposes MultiNLI internal validation errors (n=10,002) across eight diagnostic axes:
  1. Same-split linear baselines (Hypothesis-Only, Surface Lexical Overlap, Joint BoW+Surface).
  2. Accuracy, NLL, Temperature Scaling (T_opt), and 3-class logit-bias calibration ([b_E, b_N, b_C]).
  3. 3x3 confusion matrices (exact Entail / Neutral / Contra error flow).
  4. Generalization gap (fit subset vs internal_val: underfitting vs overfitting).
  5. Premise length & hypothesis length decay (state capacity & forgetting probe: d=128 vs d=256).
  6. Content-overlap x ground-truth label grid (causal Neutral / synonymy / HO-C structure).
  7. OOV/UNK sensitivity & 5-genre breakdown (telephone / government / fiction / slate / travel).
  8. Cross-model ensemble, consensus errors, and FP32-wins-over-Spiking failure inspection.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F

from Benchmarks.MNLI import (
    LABEL_TO_ID,
    LABELS,
    UNK_ID,
    MNLIData,
    MNLISplit,
    _content_overlap,
    _has_negation,
    _STOPWORDS,
    load_mnli,
    tokenize,
)
from Benchmarks.Paths import RESULTS_DIR
from Experiments.train_mnli import DEFAULT_MNLI_DIR, _trim_batch
from PolarRWKV.v1.model import PolarRWKV7Classifier


def default_checkpoints() -> list[tuple[str, Path, int, int, int]]:
    res = RESULTS_DIR
    return [
        ("L8_d256_T4_sq_goose", res / "rwkv7-mnli-L8-wide-d256/checkpoints/seed0_rwkv7_L8_d256_T4_sq_goose.pt", 256, 4, 512),
        ("L8_d256_cont_goose", res / "rwkv7-mnli-L8-wide-d256/checkpoints/seed0_rwkv7_L8_d256_cont_goose.pt", 256, 4, 512),
        ("L8_d128_T4_sq_goose", res / "rwkv7-mnli-L8/checkpoints/seed0_rwkv7_L8_T4_sq_goose.pt", 128, 4, 256),
        ("L8_d128_cont_goose", res / "rwkv7-mnli-L8/checkpoints/seed0_rwkv7_L8_cont_goose.pt", 128, 4, 256),
        ("L6_d128_T4_sq_goose", res / "rwkv7-mnli-depth-4arm/checkpoints/seed0_rwkv7_L6_T4_sq_goose.pt", 128, 4, 256),
        ("L2_d128_T4_sq", res / "rwkv7-mnli-depth-4arm/checkpoints/seed0_rwkv7_L2_T4_sq.pt", 128, 4, 256),
    ]


def load_raw_mnli_fit_val(
    data_dir: Path = DEFAULT_MNLI_DIR,
    *,
    val_size: int = 10000,
    split_seed: int = 202601,
) -> tuple[list[tuple[list[str], list[str], int, str, str, str]], list[tuple[list[str], list[str], int, str, str, str]]]:
    """Reproduce exact stratified fit/val ordering from ``multinli_1.0_train.jsonl`` with raw texts."""
    rows: list[tuple[list[str], list[str], int, str, str, str]] = []
    with (data_dir / "multinli_1.0_train.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            gl = obj.get("gold_label", "-")
            if gl not in LABEL_TO_ID:
                continue
            s1, s2 = obj["sentence1"], obj["sentence2"]
            pt = tokenize(s1) or ["<empty>"]
            ht = tokenize(s2) or ["<empty>"]
            rows.append((pt, ht, LABEL_TO_ID[gl], obj.get("genre", "unknown"), s1, s2))

    by_stratum: dict[tuple[str, int], list[int]] = {}
    for idx, (_, _, y, g, _, _) in enumerate(rows):
        by_stratum.setdefault((g, y), []).append(idx)
    rng = random.Random(split_seed)
    val_indices: set[int] = set()
    total_train = len(rows)
    for key in sorted(by_stratum):
        idxs = list(by_stratum[key])
        rng.shuffle(idxs)
        k = round(val_size * len(idxs) / total_train)
        val_indices.update(idxs[:k])

    fit_rows = [row for idx, row in enumerate(rows) if idx not in val_indices]
    val_rows = [row for idx, row in enumerate(rows) if idx in val_indices]
    return fit_rows, val_rows


def _surface_features(rows: list[tuple[list[str], list[str], int, str, str, str]]) -> torch.Tensor:
    """Compute 9 interpretable premise-hypothesis surface features per pair."""
    feats = torch.zeros((len(rows), 9), dtype=torch.float32)
    for i, (pt, ht, _, _, _, _) in enumerate(rows):
        ps = {t for t in pt if t not in _STOPWORDS}
        hs = {t for t in ht if t not in _STOPWORDS}
        inter = len(ps & hs)
        union = max(len(ps | hs), 1)
        cov_h = inter / max(len(hs), 1)
        cov_p = inter / max(len(ps), 1)
        jacc = inter / union
        novel_h = (len(hs) - inter) / max(len(hs), 1)
        lp = min(len(pt), 60) / 60.0
        lh = min(len(ht), 35) / 35.0
        ratio = len(ht) / max(len(pt), 1)
        neg_p = 1.0 if _has_negation(pt) else 0.0
        neg_h = 1.0 if _has_negation(ht) else 0.0
        feats[i] = torch.tensor([cov_h, cov_p, jacc, novel_h, lp, lh, min(ratio, 3.0) / 3.0, neg_p, neg_h])
    return feats


def fit_eval_linear_mnli(
    fit_rows: list[tuple[list[str], list[str], int, str, str, str]],
    val_rows: list[tuple[list[str], list[str], int, str, str, str]],
    *,
    mode: str,
    device: torch.device,
) -> tuple[float, float, torch.Tensor]:
    """Fast 3-class linear baselines on exact same 382.7k fit / 10k val split.

    Modes:
      - ``surface``: 9 lexical-overlap / length / negation scalar features only.
      - ``hyp_only``: hypothesis unigrams + bigrams only (Gururangan et al. artifact probe).
      - ``joint``: hypothesis 1-2gram + premise 1-gram + 9 surface features.
    """
    y_tr = torch.tensor([r[2] for r in fit_rows], dtype=torch.long, device=device)
    y_va = torch.tensor([r[2] for r in val_rows], dtype=torch.long, device=device)

    x_tr_s = _surface_features(fit_rows).to(device)
    x_va_s = _surface_features(val_rows).to(device)
    mu = x_tr_s.mean(0, keepdim=True)
    sd = x_tr_s.std(0, keepdim=True).clamp(min=1e-4)
    x_tr_s = (x_tr_s - mu) / sd
    x_va_s = (x_va_s - mu) / sd

    if mode == "surface":
        lin = torch.nn.Linear(9, 3).to(device)
        opt = torch.optim.AdamW(lin.parameters(), lr=0.05, weight_decay=1e-3)
        for _ in range(150):
            opt.zero_grad()
            loss = F.cross_entropy(lin(x_tr_s), y_tr)
            loss.backward()
            opt.step()
        with torch.no_grad():
            lg = lin(x_va_s)
            acc = float((lg.argmax(-1) == y_va).float().mean().item())
            nll = float(F.cross_entropy(lg, y_va).item())
            return acc, nll, lg.cpu()

    def extract(pt: list[str], ht: list[str]) -> list[str]:
        fs = ["H:" + t for t in ht[:35]]
        for i in range(len(ht[:35]) - 1):
            fs.append("HB:" + ht[i] + "\t" + ht[i + 1])
        if mode == "joint":
            fs.extend("P:" + t for t in pt[:60])
        return fs

    cnt: Counter[str] = Counter()
    tr_fs = []
    for pt, ht, _, _, _, _ in fit_rows:
        f = extract(pt, ht)
        tr_fs.append(f)
        cnt.update(set(f))
    kept = [k for k, c in cnt.most_common(120000) if c >= 5]
    f2i = {k: i for i, k in enumerate(kept)}
    V = len(kept)

    def to_bag(fs_list: list[list[str]]) -> tuple[torch.Tensor, torch.Tensor]:
        ids: list[int] = []
        offs: list[int] = []
        for fs in fs_list:
            offs.append(len(ids))
            seen = set()
            for f in fs:
                ci = f2i.get(f)
                if ci is not None and ci not in seen:
                    seen.add(ci)
                    ids.append(ci)
        return torch.tensor(ids, dtype=torch.long, device=device), torch.tensor(offs, dtype=torch.long, device=device)

    tr_ids, tr_off = to_bag(tr_fs)
    va_ids, va_off = to_bag([extract(pt, ht) for pt, ht, _, _, _, _ in val_rows])

    emb = torch.nn.Parameter(torch.zeros((V, 3), device=device))
    bias = torch.nn.Parameter(torch.zeros(3, device=device))
    w_s = torch.nn.Parameter(torch.zeros((9, 3), device=device))
    params = [emb, bias, w_s] if mode == "joint" else [emb, bias]
    opt = torch.optim.Adam(params, lr=0.05)

    best_acc, best_nll, best_lg = -1.0, 99.0, torch.zeros((len(val_rows), 3))
    for step in range(45):
        opt.zero_grad()
        lg = F.embedding_bag(tr_ids, emb, tr_off, mode="sum") + bias
        if mode == "joint":
            lg = lg + x_tr_s @ w_s
        loss = F.cross_entropy(lg, y_tr) + 1e-4 * (emb * emb).mean() * 30.0
        loss.backward()
        opt.step()
        if (step + 1) % 5 == 0:
            with torch.no_grad():
                vlg = F.embedding_bag(va_ids, emb, va_off, mode="sum") + bias
                if mode == "joint":
                    vlg = vlg + x_va_s @ w_s
                vacc = float((vlg.argmax(-1) == y_va).float().mean().item())
                vnll = float(F.cross_entropy(vlg, y_va).item())
                if vacc > best_acc or (vacc == best_acc and vnll < best_nll):
                    best_acc, best_nll, best_lg = vacc, vnll, vlg.cpu().clone()
    return best_acc, best_nll, best_lg


@torch.no_grad()
def eval_mnli_ckpt_logits(
    ckpt_path: Path,
    data: MNLIData,
    split: MNLISplit,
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
        num_classes=3,
        num_segments=2,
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
        pair_mode=True,
        seed=int(ck["seed"]),
    ).to(device)
    model.load_state_dict({k: v.to(device) for k, v in ck["best_model"].items()})
    model.eval()
    out: list[torch.Tensor] = []
    n = len(split.labels)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        tok = split.tokens[s:e].to(device)
        vm = split.valid_mask[s:e].to(device)
        sg = split.seg_ids[s:e].to(device)
        pm = split.prem_mask[s:e].to(device)
        hm = split.hyp_mask[s:e].to(device)
        tok, vm, sg, pm, hm = _trim_batch(tok, vm, sg, pm, hm)
        lg, _ = model(tok, vm, seg_ids=sg, prem_mask=pm, hyp_mask=hm, details=False)
        out.append(lg.cpu())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(out, dim=0)


def fit_temp_and_bias(logits: torch.Tensor, y: torch.Tensor) -> tuple[float, float, float, list[float], float]:
    """Fit post-hoc scalar temperature T (for NLL) and 3-class additive logit bias b (for Acc/NLL)."""
    # 1. Temperature scaling (1D grid + refinement)
    best_T, best_nll = 1.0, float(F.cross_entropy(logits, y).item())
    for ti in range(5, 31):
        t = ti * 0.1
        nll = float(F.cross_entropy(logits / t, y).item())
        if nll < best_nll:
            best_nll, best_T = nll, t

    # 2. 3-class bias calibration via LBFGS on NLL (keeps b_0 = 0 for identifiability)
    b = torch.zeros(3, requires_grad=True)
    opt = torch.optim.LBFGS([b], lr=0.5, max_iter=30, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / best_T + b, y)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        b_c = b - b.mean()
        cal_lg = logits / best_T + b_c
        cal_acc = float((cal_lg.argmax(-1) == y).float().mean().item())
        cal_nll = float(F.cross_entropy(cal_lg, y).item())
    return best_T, best_nll, cal_acc, [round(float(x), 3) for x in b_c], cal_nll


def main() -> None:
    parser = argparse.ArgumentParser(description="MultiNLI 1.0 architectural & task bottleneck diagnosis for PolarRWKV-7")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_MNLI_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fit-sub-rows", type=int, default=4000)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    t0 = time.perf_counter()
    data = load_mnli(args.data_dir, val_size=10000, split_seed=202601, load_dev=False)
    fit_rows, val_rows = load_raw_mnli_fit_val(args.data_dir)
    y_val = data.internal_val.labels
    raw_y = torch.tensor([r[2] for r in val_rows], dtype=torch.long)
    if not torch.equal(y_val, raw_y):
        raise RuntimeError("Label alignment mismatch against cached MNLI internal_val")
    print(f"Loaded & aligned MNLI cleanly ({time.perf_counter() - t0:.1f}s). fit={len(fit_rows)}, val={len(val_rows)}, device={device}", flush=True)

    report: dict = {"n_val": len(val_rows), "linear": {}, "models": {}, "slices": {}, "gen_gap": {}}

    # 1. Linear reference baselines
    print("\n=== 1. Same-Split Linear Baselines (382.7k fit / 10,002 val, Zero Pretraining) ===", flush=True)
    lin_logits: dict[str, torch.Tensor] = {}
    for mode, label in [
        ("surface", "Surface_Lexical_Only (9 feats)"),
        ("hyp_only", "Hyp_Only_1-2gram (no premise)"),
        ("joint", "Joint_BoW_1-2gram+Surface"),
    ]:
        acc, nll, lg = fit_eval_linear_mnli(fit_rows, val_rows, mode=mode, device=device)
        lin_logits[mode] = lg
        p = lg.argmax(-1)
        e_a = float((p[y_val == 0] == 0).float().mean())
        n_a = float((p[y_val == 1] == 1).float().mean())
        c_a = float((p[y_val == 2] == 2).float().mean())
        ho = data.internal_val.high_overlap
        ho_c = float((p[ho & (y_val == 2)] == 2).float().mean())
        report["linear"][mode] = {"acc": acc, "nll": nll, "E": e_a, "N": n_a, "C": c_a, "HO_C": ho_c}
        print(f"  {label:<32}: acc={acc*100:.2f}% nll={nll:.4f} | E={e_a*100:4.1f}% N={n_a*100:4.1f}% C={c_a*100:4.1f}% | HO-C={ho_c*100:4.1f}%", flush=True)

    # 2. Evaluate saved PolarRWKV checkpoints
    ckpts = [c for c in default_checkpoints() if c[1].is_file()]
    print("\n=== 2. PolarRWKV-7 Checkpoints: Raw vs Temperature & 3-Class Bias Calibration ===", flush=True)
    logits_map: dict[str, torch.Tensor] = {}
    for name, path, w, h, ff in ckpts:
        ts = time.perf_counter()
        lg = eval_mnli_ckpt_logits(path, data, data.internal_val, width=w, heads=h, ff_width=ff, device=device)
        logits_map[name] = lg
        pred = lg.argmax(-1)
        acc = float((pred == y_val).float().mean())
        nll = float(F.cross_entropy(lg, y_val))
        T_opt, nll_T, cal_acc, b_opt, cal_nll = fit_temp_and_bias(lg, y_val)
        pred_dist = [(pred == c).float().mean().item() * 100.0 for c in range(3)]
        report["models"][name] = {
            "acc": acc,
            "nll": nll,
            "T_opt": T_opt,
            "nll_T": nll_T,
            "cal_acc": cal_acc,
            "cal_nll": cal_nll,
            "bias_opt": b_opt,
            "pred_dist_pct": [round(x, 1) for x in pred_dist],
        }
        print(
            f"  {name:<21}: acc={acc*100:.2f}% nll={nll:.4f} | T={T_opt:.1f}->nll={nll_T:.4f} | "
            f"+bias{b_opt}->acc={cal_acc*100:.2f}% nll={cal_nll:.4f} | pred%(E/N/C)={pred_dist[0]:.1f}/{pred_dist[1]:.1f}/{pred_dist[2]:.1f} [{time.perf_counter()-ts:.1f}s]",
            flush=True,
        )

    # 3. 3x3 Confusion Matrix for L8_d256_goose vs L8_d256_cont vs L8_d128_goose
    print("\n=== 3. 3x3 Confusion Matrices (Row=True E/N/C, Col=Pred E/N/C, % of Row) ===", flush=True)
    for name in ("L8_d256_T4_sq_goose", "L8_d256_cont_goose", "L8_d128_T4_sq_goose"):
        if name not in logits_map:
            continue
        p = logits_map[name].argmax(-1)
        print(f"  [{name}]")
        for r_i, r_lbl in enumerate(("True E", "True N", "True C")):
            m = y_val == r_i
            cnt = float(m.sum().item())
            row_pct = [float((p[m] == c_i).sum().item()) / cnt * 100.0 for c_i in range(3)]
            print(f"    {r_lbl}: Pred E={row_pct[0]:5.1f}%  Pred N={row_pct[1]:5.1f}%  Pred C={row_pct[2]:5.1f}%")

    # 4. Generalization Gap (Fit Sub vs Val)
    n_fit = min(args.fit_sub_rows, len(data.fit.labels))
    fit_sub = MNLISplit(
        name="fit_sub",
        tokens=data.fit.tokens[:n_fit],
        valid_mask=data.fit.valid_mask[:n_fit],
        seg_ids=data.fit.seg_ids[:n_fit],
        prem_mask=data.fit.prem_mask[:n_fit],
        hyp_mask=data.fit.hyp_mask[:n_fit],
        labels=data.fit.labels[:n_fit],
        high_overlap=data.fit.high_overlap[:n_fit],
        neg_asym=data.fit.neg_asym[:n_fit],
        genres=data.fit.genres[:n_fit],
    )
    print(f"\n=== 4. Generalization Gap (First {n_fit} Fit Rows vs 10,002 Val Rows) ===", flush=True)
    for name, path, w, h, ff in ckpts[:4]:
        lg_tr = eval_mnli_ckpt_logits(path, data, fit_sub, width=w, heads=h, ff_width=ff, device=device)
        tr_acc = float((lg_tr.argmax(-1) == fit_sub.labels).float().mean())
        tr_nll = float(F.cross_entropy(lg_tr, fit_sub.labels))
        va_acc = float((logits_map[name].argmax(-1) == y_val).float().mean())
        va_nll = float(F.cross_entropy(logits_map[name], y_val))
        report["gen_gap"][name] = {"fit_acc": tr_acc, "fit_nll": tr_nll, "val_acc": va_acc, "val_nll": va_nll, "gap": tr_acc - va_acc}
        print(f"  {name:<21}: fit={tr_acc*100:.2f}% (nll={tr_nll:.4f}) -> val={va_acc*100:.2f}% (nll={va_nll:.4f}) | gap={(tr_acc-va_acc)*100:+.2f} pp")

    c_map = {n: (logits_map[n].argmax(-1) == y_val) for n in logits_map}
    c_s256 = c_map["L8_d256_T4_sq_goose"]
    c_c256 = c_map["L8_d256_cont_goose"]
    c_s128 = c_map["L8_d128_T4_sq_goose"]
    c_c128 = c_map["L8_d128_cont_goose"]
    c_joint = (lin_logits["joint"].argmax(-1) == y_val)

    # 5. Premise Length & Hypothesis Length Decay (State Capacity Probe)
    prem_len = data.internal_val.prem_mask.sum(dim=1)
    hyp_len = data.internal_val.hyp_mask.sum(dim=1)
    print("\n=== 5. State Capacity & Forgetting Probe: Premise Length & Hypothesis Length ===", flush=True)
    for lo, hi, lbl in [(0, 15, "prem <15"), (15, 30, "prem 15-29"), (30, 45, "prem 30-44"), (45, 999, "prem >=45")]:
        m = (prem_len >= lo) & (prem_len < hi)
        s128, s256 = float(c_s128[m].float().mean()) * 100, float(c_s256[m].float().mean()) * 100
        c128, c256 = float(c_c128[m].float().mean()) * 100, float(c_c256[m].float().mean()) * 100
        print(f"  {lbl:<11} (n={int(m.sum()):>4}): d128_sp={s128:5.1f}% -> d256_sp={s256:5.1f}% ({s256-s128:+.1f}) | d128_fp={c128:5.1f}% -> d256_fp={c256:5.1f}% ({c256-c128:+.1f})")
    for lo, hi, lbl in [(0, 8, "hyp <8"), (8, 14, "hyp 8-13"), (14, 20, "hyp 14-19"), (20, 999, "hyp >=20")]:
        m = (hyp_len >= lo) & (hyp_len < hi)
        s128, s256 = float(c_s128[m].float().mean()) * 100, float(c_s256[m].float().mean()) * 100
        c128, c256 = float(c_c128[m].float().mean()) * 100, float(c_c256[m].float().mean()) * 100
        print(f"  {lbl:<11} (n={int(m.sum()):>4}): d128_sp={s128:5.1f}% -> d256_sp={s256:5.1f}% ({s256-s128:+.1f}) | d128_fp={c128:5.1f}% -> d256_fp={c256:5.1f}% ({c256-c128:+.1f})")

    # 6. Content Overlap x Ground-Truth Label Grid (Causal Blindspot Probe)
    ov = torch.tensor([_content_overlap(pt, ht) for pt, ht, *_ in val_rows], dtype=torch.float32)
    print("\n=== 6. Content Overlap x True Label Grid (L8_d256 Spiking vs FP32 vs Joint Linear) ===", flush=True)
    for lo, hi, ov_lbl in [(0.0, 0.30, "LowOv <0.3"), (0.30, 0.60, "MidOv .3-.6"), (0.60, 1.01, "HiOv >=0.6")]:
        m_ov = (ov >= lo) & (ov < hi)
        parts = []
        for c_i, c_lbl in enumerate(("E", "N", "C")):
            m = m_ov & (y_val == c_i)
            parts.append(
                f"{c_lbl}(n={int(m.sum()):>4}): sp={c_s256[m].float().mean()*100:4.1f}% fp={c_c256[m].float().mean()*100:4.1f}% lin={c_joint[m].float().mean()*100:4.1f}%"
            )
        print(f"  {ov_lbl:<11} | " + " | ".join(parts))

    # 7. OOV/UNK Sensitivity & 5-Genre Breakdown
    print("\n=== 7. OOV/UNK Sensitivity & 5-Genre Breakdown ===", flush=True)
    unk_h = ((data.internal_val.tokens == UNK_ID) & data.internal_val.hyp_mask).sum(dim=1)
    unk_p = ((data.internal_val.tokens == UNK_ID) & data.internal_val.prem_mask).sum(dim=1)
    unk_tot = unk_h + unk_p
    for m, lbl in [
        (unk_tot == 0, "0 UNKs"),
        ((unk_tot >= 1) & (unk_tot <= 2), "1-2 UNKs"),
        (unk_tot >= 3, ">=3 UNKs"),
        (unk_h >= 1, "Hyp has UNK"),
    ]:
        print(f"  {lbl:<12} (n={int(m.sum()):>4}): d256_sp={c_s256[m].float().mean()*100:5.1f}% | d256_fp={c_c256[m].float().mean()*100:5.1f}% | joint_lin={c_joint[m].float().mean()*100:5.1f}%")

    genres = data.internal_val.genres
    for g in sorted(set(genres)):
        m = torch.tensor([x == g for x in genres], dtype=torch.bool)
        print(
            f"  genre={g:<11} (n={int(m.sum()):>4}): d128_sp={c_s128[m].float().mean()*100:5.1f}% -> "
            f"d256_sp={c_s256[m].float().mean()*100:5.1f}% | d256_fp={c_c256[m].float().mean()*100:5.1f}% | joint_lin={c_joint[m].float().mean()*100:5.1f}%"
        )

    # 8. Ensemble, Agreement & Diagnostic Failure Snippets
    print("\n=== 8. Ensemble, Agreement & Failure Modes ===", flush=True)
    p_s256 = F.softmax(logits_map["L8_d256_T4_sq_goose"], -1)
    p_c256 = F.softmax(logits_map["L8_d256_cont_goose"], -1)
    p_s128 = F.softmax(logits_map["L8_d128_T4_sq_goose"], -1)
    p_c128 = F.softmax(logits_map["L8_d128_cont_goose"], -1)
    p_all6 = sum(F.softmax(logits_map[n], -1) for n in logits_map) / float(len(logits_map))
    p_sp_only = sum(F.softmax(logits_map[n], -1) for n in logits_map if "cont" not in n) / float(sum(1 for n in logits_map if "cont" not in n))
    p_256_pair = 0.5 * (p_s256 + p_c256)
    print(f"  Spiking-Only 4-Model Ensemble : {(p_sp_only.argmax(-1) == y_val).float().mean().item()*100:.2f}% (nll={F.nll_loss(p_sp_only.clamp(min=1e-7).log(), y_val):.4f})")
    print(f"  L8_d256 (Spiking+FP32) Pair   : {(p_256_pair.argmax(-1) == y_val).float().mean().item()*100:.2f}% (nll={F.nll_loss(p_256_pair.clamp(min=1e-7).log(), y_val):.4f})")
    print(f"  All-6 PolarRWKV Ensemble      : {(p_all6.argmax(-1) == y_val).float().mean().item()*100:.2f}% (nll={F.nll_loss(p_all6.clamp(min=1e-7).log(), y_val):.4f})")

    both_wrong = (~c_s256) & (~c_c256)
    fp_only_ok = (~c_s256) & c_c256
    sp_only_ok = c_s256 & (~c_c256)
    all6_wrong = torch.ones_like(y_val, dtype=torch.bool)
    for n in logits_map:
        all6_wrong &= ~c_map[n]
    print(f"  L8_d256 Spiking & FP32 BOTH wrong: {int(both_wrong.sum())}/{len(y_val)} ({both_wrong.float().mean()*100:.2f}%) | ALL 6 models wrong: {int(all6_wrong.sum())} ({all6_wrong.float().mean()*100:.2f}%)")
    print(f"  L8_d256 FP32 right, Spiking wrong: {int(fp_only_ok.sum())} ({fp_only_ok.float().mean()*100:.2f}%) | Spiking right, FP32 wrong: {int(sp_only_ok.sum())} ({sp_only_ok.float().mean()*100:.2f}%)")

    # Breakdown of FP32-right / Spiking-wrong by true class & pred class
    if int(fp_only_ok.sum()) > 0:
        sp_pred_fpo = logits_map["L8_d256_T4_sq_goose"].argmax(-1)[fp_only_ok]
        y_fpo = y_val[fp_only_ok]
        pairs = Counter((LABELS[int(yt)][:1].upper(), LABELS[int(yp)][:1].upper()) for yt, yp in zip(y_fpo, sp_pred_fpo))
        print("  FP32-right / Spiking-wrong top (True->SpPred):", pairs.most_common(6))

    # Top high-confidence ALL-6-wrong consensus errors (label noise / world-knowledge ceiling)
    p_gold = p_all6[torch.arange(len(y_val)), y_val]
    p_max_wrong, pred_wrong = p_all6.max(dim=-1)
    hi_cons = all6_wrong & (p_max_wrong >= 0.80)
    print(f"  ALL-6 wrong with consensus P(wrong) >= 0.80: {int(hi_cons.sum())}/{len(y_val)} ({hi_cons.float().mean()*100:.2f}%)")
    idx_hi = torch.where(all6_wrong)[0]
    ord_hi = torch.argsort(p_max_wrong[idx_hi], descending=True)
    print("\n  --- Sample Top-5 ALL-6 Consensus Errors ---")
    for rank, k in enumerate(ord_hi[:5]):
        i = int(idx_hi[k])
        _, _, yt, g, s1, s2 = val_rows[i]
        print(f"  #{rank+1} [{g}, True={LABELS[yt]}, Cons={LABELS[int(pred_wrong[i])]}({p_max_wrong[i]:.2f}), ov={ov[i]:.2f}]")
        print(f"     P: {s1[:160]}")
        print(f"     H: {s2[:160]}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
