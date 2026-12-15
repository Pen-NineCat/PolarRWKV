"""Serial L8 replication using the locked seed-zero protocol. Run from the experiment root."""

import ctypes
import hashlib
import json
import os
from importlib.metadata import distribution
from pathlib import Path
import subprocess
import sys

from Benchmarks.IO import _atomic_write_json, _safe_arm_filename
from Benchmarks.Paths import E1_DIR, REPO_ROOT, RESULTS_DIR


NAME = "rwkv7-long-paired-l8-d256-s012-v2"
LOCAL = REPO_ROOT.parent / "LocalData" / "PolarRWKV"
ROOT = LOCAL / NAME
SEED0 = {"T4": RESULTS_DIR / "rwkv7-long-lm-L8-d256-ctx256",
         "K4_budget": LOCAL / "rwkv7-long-k4-budget-l8-d256-s0-v2"}
ARMS = {"T4": "long_lm_spike_only", "K4_budget": "long_lm_k4_budget"}
ZERO_COST = "b1a7f135213ca4b9e1117d317798f44467c06af0468632b07526f0da2008552c"
COUNTS = {"val_e1_64": 1165819, "val_ctx": 1165312, "val_stream_4096": 1163264,
          "test_e1_64": 950772, "test_ctx": 950528, "test_stream_4096": 946176}


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def need(condition, description):
    if not condition:
        raise ValueError(description)


def paths(arm, seed, cfg):
    folder = ROOT / arm / f"seed{seed}" if seed else SEED0[arm]
    group = "long_lm_2arm" if arm == "T4" and seed == 0 else ARMS[arm]
    summary = folder / f"summary_{group}_L8_d256_ctx256_s5000_seeds{seed}.json"
    checkpoint = folder / "checkpoints" / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.pt"
    return summary, checkpoint


def protocol():
    import torch
    from Experiments.train_lm_long import get_long_lm_arm_configs
    from PolarRWKV.v2 import model
    zero = SEED0["K4_budget"]
    need(sha(zero / "full_val_cost.json") == ZERO_COST, "Changed seed-zero cost audit")
    old = read(zero / "protocol.json")
    summary = read(paths("K4_budget", 0, old["arms"][0])[0])
    need(summary.get("protocol") == old, "Unmatched seed-zero protocol")
    args = {k: v for k, v in old["args"].items() if k not in ("arm_set", "data_dir", "seeds")}
    sources = dict(old["sources"])
    for key, digest in sources.items():
        if key.startswith("PolarRWKV/"):
            path = Path(model.__file__).resolve().parents[2] / key
        elif key.endswith((".json", ".pt")):
            path = E1_DIR / key
        else:
            path = REPO_ROOT / key
        need(sha(path) == digest, f"Changed seed-zero source or data: {path}")
    for key in ("Benchmarks/ByteLM.py", "Benchmarks/IO.py", "Benchmarks/Sources.py",
                "Benchmarks/Paths.py", "Experiments/train_long_pairs.py"):
        sources[key] = sha(REPO_ROOT / key)
    commit = json.loads(distribution("prts").read_text("direct_url.json"))["vcs_info"]["commit_id"]
    need(old["prts"] == commit, "PRTS pin changed")
    configs = {arm: get_long_lm_arm_configs(group, n_layers=8, width=256)[0] for arm, group in ARMS.items()}
    return dict(seeds=[0, 1, 2], args=args, configs=configs, prts=commit, torch=str(torch.__version__),
                sources=sources, seed0_audit_sha256=ZERO_COST,
                selection="minimum 1024-window validation subset NLL, every 500 steps",
                difference="K4_budget minus T4 by training seed, with seeds 1 and 2 also shown separately",
                cost="all 4552 validation blocks, ratio of means", batch_rng="seed * 10007 + 202603",
                calibration_rng="seed * 1009 + 777", cublas=":4096:8")


def validate(plan, arm, seed):
    import torch
    from Experiments.budget import build_lm
    cfg = plan["configs"][arm]
    summary, checkpoint = paths(arm, seed, cfg)
    hashes = dict(summary=sha(summary), checkpoint=sha(checkpoint))
    if not seed:
        ref = read(SEED0["K4_budget"] / "full_val_cost.json")
        field = "reference_sha256" if arm == "T4" else "candidate_sha256"
        need(hashes == dict(summary=ref[field], checkpoint=ref[arm]["checkpoint_sha256"]), "Changed seed 0")
    doc = read(summary)
    need(doc["seeds"] == [seed], f"Seed mismatch: {summary}")
    for k, v in plan["args"].items():
        if k not in ("calib_blocks", "eval_every", "save_ckpt"):
            need(doc[k] == v, f"Wrong {k} in {summary}")
    if seed:
        need(doc["arm_set"] == ARMS[arm], "Unexpected arm")
        for name in ("Experiments/train_lm.py", "Experiments/train_lm_long.py",
                     "PolarRWKV/v1/model.py", "PolarRWKV/v1/quantizer.py", "PolarRWKV/v1/wkv7.py"):
            need(doc["code_hashes"][name] == plan["sources"][name], f"Code mismatch: {name}")
        if arm == "K4_budget":
            need(doc["protocol"]["prts"] == plan["prts"], "PRTS mismatch")
            need(all(doc["protocol"]["args"][k] == v for k, v in plan["args"].items()), "Schedule changed")
    rec, = [r for r in doc["results"] if r["config"] == cfg and r["seed"] == seed]
    need(rec["n_params"] == 4628645, "Wrong model size")
    hist = rec["history"]
    need([r["step"] for r in hist] == list(range(500, 5001, 500)), "Incomplete training history")
    need(rec["best_step"] == min(hist, key=lambda r: r["val_nll"])["step"], "Wrong checkpoint selected")
    for field, n in COUNTS.items():
        score = rec[field]
        need(score.get("n_tokens", score.get("n_targets")) == n and 0 < score["nll"] < 20
             and 0 <= score["acc"] <= 1, f"Incomplete evaluation: {field}")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    need(all(state[k] == rec[k] for k in ("config", "seed", "best_step")), "Checkpoint metadata mismatch")
    model = build_lm(cfg, seed=seed, n_layers=8, width=256, heads=4, ff_width=512, vocab_size=rec["vocab_size"])
    model.load_state_dict(state["best_model"], strict=True)
    return rec, hashes


def run_logged(cmd, folder):
    # K4_budget verifies that the run directory is empty before writing protocol.json.
    pending = folder.with_suffix(".running.log")
    with pending.open("a", encoding="utf-8") as log:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace") as job:
            for line in job.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if job.wait():
                raise subprocess.CalledProcessError(job.returncode, cmd)
    pending.rename(folder / "train.log")


def train(plan, arm, seed):
    summary, ckpt = paths(arm, seed, plan["configs"][arm])
    folder = summary.parent
    stamp = folder / "verified.json"
    if seed and not summary.exists():
        folder.mkdir(parents=True, exist_ok=True)
        need(not ckpt.exists() and not list(folder.glob("units*/*.json")), "Partial run requires inspection")
        cmd = [sys.executable, "-u", "-m", "Experiments.train_lm_long",
               "--arm-set", ARMS[arm], "--seeds", str(seed), "--output-dir", str(folder)]
        for k, v in plan["args"].items():
            cmd.append("--" + k.replace("_", "-"))
            if v is not True:
                cmd.append(str(v))
        print(f"Starting {arm} seed {seed}", flush=True)
        run_logged(cmd, folder)
    rec, hashes = validate(plan, arm, seed)
    if seed:
        if stamp.exists():
            need(read(stamp) == hashes, f"Run changed: {stamp}")
        else:
            _atomic_write_json(stamp, hashes)
    print(f"Verified {arm} seed {seed}, best step {rec['best_step']}", flush=True)


def main():
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUTF8="1")
    need(Path.cwd() == REPO_ROOT, "Run from the PolarRWKV root")
    plan = protocol()
    protocol_path = ROOT / "paired_protocol.json"
    if protocol_path.exists():
        need(read(protocol_path) == plan, "Different protocol in existing run directory")
    else:
        ROOT.mkdir(parents=True, exist_ok=False)
        _atomic_write_json(protocol_path, plan)
    for arm in ARMS:
        train(plan, arm, 0)
    for seed in (1, 2):
        for arm in (list(ARMS) if seed == 1 else list(reversed(ARMS))):
            train(plan, arm, seed)
    subprocess.run([sys.executable, "-u", "-m", "Diagnostics.diag_long_pairs"], check=True)


if __name__ == "__main__":
    # Temporary request while the queue runs. Release it even on a failed job.
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
