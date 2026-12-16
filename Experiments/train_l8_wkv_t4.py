"""Train the WKV_T4 intervention against the frozen L8 protocol."""

import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import sys

import torch

from Benchmarks.ByteLM import BOS_ID, BYTE_OFFSET, CORPUS_SPECS, EOS_ID, prepare_corpus, strip_gutenberg
from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import E1_DIR, REPO_ROOT
from Experiments.budget import build_lm
from Experiments.train_l8_ablation import BASES, SEEDS, SHAPE, baseline, configure
from Experiments.train_lm_long import load_gutenberg_streams, run_long_lm_arm
from Experiments.train_long_pairs import COUNTS, LOCAL, need, read, run_logged, sha
from Diagnostics.diag_l8_replay import FROZEN


NAME = "rwkv7-l8-wkv-t4-s012-v1"
ARM = "WKV_T4"
OUT = LOCAL / NAME
RESTORED = ("in", "v", "o")
PREDICTIONS = REPO_ROOT / "Docs/Results/PolarRWKV7_L8_WKV_T4_实验预测.md"
# Ordered before any scoring, with one novel per author.
BOOKS = (
    (1260, "Charlotte Brontë", "Jane Eyre"),
    (550, "George Eliot", "Silas Marner"),
    (2701, "Herman Melville", "Moby Dick"),
    (73, "Stephen Crane", "The Red Badge of Courage"),
    (541, "Edith Wharton", "The Age of Innocence"),
    (4276, "Elizabeth Gaskell", "North and South"),
)


def configuration(configs):
    t4, budget = (configs[a] for a in BASES)
    # E and D inherit v_mode unless explicitly set in the v1 constructor.
    v_mode = budget.get("v_mode", budget["mode"])
    return {**budget, **{site + "_mode": t4[site + "_mode"] for site in RESTORED},
            "e_mode": budget.get("e_mode", v_mode), "deep_mode": budget.get("deep_mode", v_mode),
            "name": "L8_d256_WKV_T4_goose",
            "site_rate_targets": {k: v for k, v in budget["site_rate_targets"].items() if k not in RESTORED}}


def books():
    import hashlib

    heldout, metadata = [], []
    original_authors = {author.partition(" (")[0] for _, _, author, _ in CORPUS_SPECS}
    for book_id, author, title in BOOKS:
        need(author not in original_authors, "New author overlaps the original E1 corpus")
        path = OUT / "books" / f"pg{book_id}.txt"
        raw = path.read_bytes()
        raw_text = raw.decode("utf-8", errors="strict")
        need("*** START OF " in raw_text and "*** END OF " in raw_text, f"Missing Gutenberg boundaries: {book_id}")
        body = strip_gutenberg(raw_text).encode("utf-8")
        need(100_000 < len(body) < 3_000_000, f"Unexpected length: {book_id}")
        stem = str(book_id)
        heldout.append((stem, torch.tensor([BOS_ID, *(b + BYTE_OFFSET for b in body), EOS_ID], dtype=torch.long)))
        metadata.append(dict(id=stem, author=author, title=title,
                             url=f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
                             raw_sha256=hashlib.sha256(raw).hexdigest(), body_sha256=hashlib.sha256(body).hexdigest(),
                             body_bytes=len(body), targets=(len(body) + 1) // 256 * 256))
    return heldout, metadata


def plan():
    original, pairs = baseline()
    _, book_metadata = books()
    return dict(name=NAME, reference=FROZEN, reference_hashes=pairs["hashes"], original=original,
                config=configuration(original["configs"]), seeds=list(SEEDS), books=book_metadata,
                train_source=sha(Path(__file__)), prediction_sha256=sha(PREDICTIONS),
                train_eval_original_test=False)


def location(seed):
    return OUT / f"seed{seed}"


def restore_model(config, seed, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    need(state["config"] == config and state["seed"] == seed, "Checkpoint metadata differs")
    model = build_lm(config, seed=seed, **SHAPE)
    model.load_state_dict(state["best_model"], strict=True)
    return state["best_step"], model


def verify_selection(plan_record, seed, record):
    args = plan_record["original"]["args"]
    need(record["seed"] == seed and record["config"] == plan_record["config"], "Unexpected seed or config")
    need(record["n_params"] == 4628645 and all(record[k] == args[k] for k in
         (*SHAPE, "seq_len", "max_steps", "batch_size", "grad_accum", "lr", "weight_decay")),
         "Unexpected training schedule")
    need([r["step"] for r in record["history"]] == list(range(500, 5001, 500)), "Incomplete run")
    need(min(record["history"], key=lambda r: r["val_nll"])["step"] == record["best_step"],
         "Incorrect validation selection")
    for field, count in COUNTS.items():
        score = record[field]
        if field.startswith("val"):
            need(score.get("n_tokens", score.get("n_targets")) == count, f"Incomplete {field}")
        else:
            need(score is None, f"Unexpected score on old test set: {field}")


def identify(plan_record, seed):
    folder = location(seed)
    info = read(folder / "run.json")
    need(info["protocol_sha256"] == sha(OUT / "protocol.json"), "Unmatched protocol")
    need(info["checkpoint_sha256"] == sha(folder / "best.pt"), "Unmatched weights")
    verify_selection(plan_record, seed, info["record"])
    return info


def load_run(plan_record, seed):
    info = identify(plan_record, seed)
    step, model = restore_model(plan_record["config"], seed, location(seed) / "best.pt")
    need(step == info["record"]["best_step"], "Incorrect checkpoint step")
    return info, model


def train(plan_record, seed):
    folder = location(seed)
    folder.mkdir(parents=True, exist_ok=True)
    need(not (folder / "run.json").exists(), "Completed training already exists")
    need(not (folder / "best.pt").exists(), "Unverified final checkpoint")
    args = dict(plan_record["original"]["args"])
    args.pop("save_ckpt")
    args.update(device=torch.device(args["device"]), eval_test=False)
    pending = folder / "pending.pt"
    need(not pending.exists(), "Previous run stopped after training, retain its partial checkpoint")
    streams = load_gutenberg_streams(E1_DIR, load_test=False)
    rec = run_long_lm_arm(plan_record["config"], streams, prepare_corpus(E1_DIR, load_test=False),
                          seed=seed, ckpt_path=pending, **args)
    verify_selection(plan_record, seed, rec)
    pending.rename(folder / "best.pt")
    _atomic_write_json(folder / "run.json", dict(record=rec, checkpoint_sha256=sha(folder / "best.pt"),
                                                protocol_sha256=sha(OUT / "protocol.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--job", type=int, choices=SEEDS)
    args = parser.parse_args()
    configure()
    need(Path.cwd() == REPO_ROOT, "Run at the PolarRWKV root")
    p = plan()
    path = OUT / "protocol.json"
    if args.freeze and not path.exists():
        _atomic_write_json(path, p)
    need(path.exists() and p == read(path), "Freeze the exact protocol before training")
    if args.freeze:
        print(f"Frozen protocol SHA-256 {sha(path)}")
    elif args.job is not None:
        train(p, args.job)
    else:
        for seed in SEEDS:
            if not (location(seed) / "run.json").exists():
                location(seed).mkdir(parents=True, exist_ok=True)
                print(f"Training WKV_T4 seed {seed}", flush=True)
                run_logged([sys.executable, "-u", "-m", "Experiments.train_l8_wkv_t4", "--job", str(seed)],
                           location(seed))
            info, _ = load_run(p, seed)
            print(f"Verified WKV_T4 seed {seed}, best step {info['record']['best_step']}", flush=True)
        subprocess.run([sys.executable, "-u", "-m", "Diagnostics.diag_l8_wkv_t4"], check=True)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
