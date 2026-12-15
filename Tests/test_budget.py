import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch

from Experiments.budget import budget_protocol, build_lm
from Diagnostics.diag_budget_delay import trials
from Experiments.train_lm_long import evaluate_blocks, get_long_lm_arm_configs
from Experiments.train_state_tasks import get_state_arm_configs
from PolarRWKV.v1.model import PolarRWKV7LM as LegacyLM
from PolarRWKV.v2 import PolarRWKV7LM


class TestBudgetTransfer(unittest.TestCase):
    def test_delay_controls_preserve_latest_value(self):
        cases, answers = trials(16, 123)
        self.assertEqual(len(cases), 6)
        for (slots, writes), tokens in cases.items():
            self.assertTrue(torch.equal(tokens[:, :51], cases[20, 6][:, :51]))
            self.assertEqual(tokens.shape[1] - 1 - 50, 3 * slots + 2)
            for row, (new, old) in zip(tokens.tolist(), answers.tolist()):
                key = row[-1]
                self.assertEqual(row[48:51], [1, key, new])
                self.assertEqual(row[row.index(key) + 1], old)
                self.assertNotEqual(new, old)
                self.assertEqual(row[51:-2].count(1), writes)
                self.assertNotIn(key, row[51:-2])

    def test_state_budget_and_baseline(self):
        cfg, = get_state_arm_configs("state_k4_budget", site_rate_targets={"v": 0.48})
        model = build_lm(cfg, n_layers=2, width=32, heads=4, ff_width=64)
        self.assertIsInstance(model, PolarRWKV7LM)
        self.assertEqual(model.blocks[1].wkv.v_quant.rate_target, 0.48)
        self.assertEqual(model.blocks[0].ffn_mid_quant.rate_target, 0.359)
        self.assertEqual(model.blocks[0].wkv.r_quant.rate_target, 0.2)
        t4 = get_state_arm_configs("state_core")[1]
        self.assertIs(type(build_lm(t4, n_layers=2)), LegacyLM)
        with self.assertRaises(ValueError):
            get_state_arm_configs("state_core", site_rate_targets={"v": 0.48})

    def test_goose_budget(self):
        cfg, = get_long_lm_arm_configs("long_lm_k4_budget", n_layers=2, width=32)
        model = build_lm(cfg, n_layers=2, width=32, heads=4, ff_width=64)
        self.assertTrue(model.use_v_first and model.use_out_gate and model.depth_scaled_init)
        ids = torch.arange(3, 83).view(5, 16)
        out = evaluate_blocks(model, ids, ids, torch.device("cpu"), batch_size=3, collect_details=True)
        self.assertEqual(out["sites"]["f2"]["power_levels"], 5)
        self.assertGreater(out["graded"]["shift_add_per_syn"], 0)
        self.assertEqual(model.blocks[0].wkv.o_quant.norm, "none")

    def test_cache_rejects_changed_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(output_dir=Path(tmp), max_steps=8)
            arms = get_state_arm_configs("state_k4_budget")
            budget_protocol(args, arms, {})
            cfg = json.loads((Path(tmp) / "protocol.json").read_text(encoding="utf-8"))
            self.assertEqual(budget_protocol(args, arms, {}), cfg)
            arms[0]["site_rate_targets"]["v"] = 0.48
            with self.assertRaises(ValueError):
                budget_protocol(args, arms, {})
