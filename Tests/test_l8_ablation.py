"""Regression tests for site masks, paired contrasts and immutable analysis outputs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from Diagnostics.diag_l8_ablation import COST, GROUPS, TARGET, analyze, archive, byte_metrics
from Experiments.budget import build_lm
from Experiments.train_l8_ablation import ARMS, BASES, QUEUE, SEEDS, ablations
from Experiments.train_lm_long import evaluate_blocks, get_long_lm_arm_configs
from Experiments.train_long_pairs import sha


class L8AblationTest(unittest.TestCase):
    def test_queue_is_balanced(self):
        self.assertEqual(len(set(QUEUE)), 9)
        self.assertEqual(set(QUEUE), {(s, a) for s in SEEDS for a in ARMS})
        for i in range(3):
            self.assertEqual({a for _, a in QUEUE[i::3]}, set(ARMS))

    def test_sites_are_exactly_the_reference_modes(self):
        configs = {name: get_long_lm_arm_configs(group, n_layers=8, width=256)[0]
                   for name, group in zip(BASES, ("long_lm_spike_only", "long_lm_k4_budget"))}
        models = {a: build_lm(cfg, n_layers=2, width=32, heads=4, ff_width=64, seed=1)
                  for a, cfg in {**configs, **ablations(configs)}.items()}

        def sites(m, i):
            block = m.blocks[i]
            w = block.wkv
            qs = [m.embed_quant, block.in_quant, w.r_quant, w.k_quant, w.v_quant, w.o_quant,
                  block.ffn_in_quant, block.ffn_mid_quant, m.deep_quant]
            return [(q.mode, q.steps, q.rate_target, q.surrogate, q.norm) for q in qs]

        for arm, mask in (("D_T4", [8]), ("FFN_T4", [6, 7]), ("WKV_only", [0, 6, 7, 8])):
            m = models[arm]
            self.assertTrue(m.use_out_gate and m.use_v_first and m.depth_scaled_init)
            for i in range(2):
                base, budget = [sites(models[a], i) for a in BASES]
                self.assertEqual(sites(m, i), [base[j] if j in mask else budget[j] for j in range(9)])
            for k, v in models["T4"].state_dict().items():
                self.assertTrue(torch.equal(v, m.state_dict()[k]), k)
            ids = torch.arange(3, 83).view(5, 16)
            score = evaluate_blocks(m, ids, ids, torch.device("cpu"), collect_details=True, batch_size=3)
            self.assertTrue(0 < score["graded"]["shift_add_per_syn"] < 2)

    def test_compare_both_references_and_reject_mismatched_seed(self):
        rows = {s: {a: dict(arm=a, seed=s, best_step=5000, shift_add_per_syn=0.5 - i / 20,
                            test_ctx_acc_pct=60 + s - i / 10) for i, a in enumerate(GROUPS)} for s in SEEDS}
        result = analyze(rows)["contrasts"]["D_T4"]
        self.assertAlmostEqual(result["T4"][TARGET]["delta"], -0.2)
        self.assertAlmostEqual(result["K4_budget"][TARGET]["delta"], -0.1)
        self.assertAlmostEqual(result["T4"]["saving_pct"], 20)
        self.assertAlmostEqual(result["K4_budget"][COST]["delta"], -0.05)
        rows[0]["T4"]["seed"] = 2
        with self.assertRaises(ValueError):
            analyze(rows)

    def test_byte_replay_checks_original_hits(self):
        y = np.array([4, 5, 6])
        groups = y, {"inside": np.array([True, True, False])}
        data = dict(y=y, rank=np.array([2, 1, 10]), nll=np.ones(3))
        row = dict(test_ctx_acc_pct=100/3, test_ctx_nll=1)
        metrics = byte_metrics(row, data, "test", groups)
        self.assertEqual(metrics["test_ctx_inside"], 50)
        self.assertAlmostEqual(metrics["test_ctx_inside_weighted"], 100/3)
        row["test_ctx_acc_pct"] += 1
        with self.assertRaises(ValueError):
            byte_metrics(row, data, "test", groups)

    def test_zip_immutable_on_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            path.write_bytes(b"abc")
            files = {"s0/summary.json": path}
            info = archive(files, path.parent)
            self.assertEqual(info, archive(files, path.parent))
            path.write_bytes(b"def")
            with self.assertRaises(ValueError):
                archive(files, path.parent)
            self.assertEqual(sha(path.parent / info["file"]), info["sha256"])
