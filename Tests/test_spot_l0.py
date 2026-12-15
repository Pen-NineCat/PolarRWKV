"""Protocol checks for single-site SPoT L0 experiments."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from Diagnostics.diag_spot_l0 import paired, recovery, score_with_cost
from Diagnostics.diag_spot_l0_residual import score_scales
from Diagnostics.diag_spot_spacing import evaluate
from Experiments.train_lm import evaluate_rwkv, spot_configs
from Experiments.train_spot_l0 import FirstEventT4, build_model
from PolarRWKV.v1.model import PolarRWKV7LM
from PolarRWKV.v1.quantizer import PolarSpikeQuantizer


class TestSpotL0(unittest.TestCase):
    def test_final_ffn_replay_matches_direct_intervention(self):
        model = build_model("f2").eval()
        valid = torch.tensor([[True] * 4, [True, True, False, False]])
        data = SimpleNamespace(inputs=torch.arange(8).reshape(2, 4), targets=torch.arange(1, 9).reshape(2, 4),
                               valid_mask=valid, target_mask=valid)
        replay = score_scales(model, data, "cpu")
        for scale, scores in replay.items():
            with model.blocks[-1].fc2.register_forward_hook(lambda m, x, y: y * scale):
                np.testing.assert_array_equal(scores, evaluate(model, data, "cpu"))

    def test_cost_with_mixed_layers_and_partial_batch(self):
        torch.manual_seed(7)
        valid = torch.ones(65, 4, dtype=torch.bool)
        valid[-1, -2:] = False
        scored = valid.clone()
        scored[:, 0] = False
        data = SimpleNamespace(inputs=torch.randint(3, 259, valid.shape), targets=torch.randint(3, 259, valid.shape),
                               valid_mask=valid, target_mask=scored)
        for site in ("f1", "f2"):
            model = build_model(site).eval()
            rows, cost = score_with_cost(model, data, "cpu")
            detail = evaluate_rwkv(model, data, torch.device("cpu"))
            self.assertEqual(len(rows), scored.sum().item())
            self.assertEqual(rows[:, 2].mean(), detail["acc"])
            self.assertAlmostEqual(rows[:, 0].mean(), detail["nll"], places=6)
            self.assertEqual(cost["graded"], detail["graded"])
            self.assertGreater(cost["L0"][site]["double_frac"], 0)
            other = "f2" if site == "f1" else "f1"
            self.assertEqual(cost["L0"][other]["double_frac"], 0)

    def test_paired_book_target_accounting(self):
        ref = np.zeros((5, 6))
        ref[:, 2] = [1, 1, 0, 0, 0]
        alt = ref.copy()
        alt[:, 2] = [0, 1, 1, 1, 0]
        alt[:, :2] = [0.5, 0.25]
        report = paired(ref, alt, np.array([0, 0, 0, 1, 1]), ["a", "b"],
                        np.array(["space", "space", "inside_word", "space", "space"]))
        self.assertEqual(report["delta_pp_nll_cond_merged"], [20, 0.5, 0.25, 0.25])
        self.assertEqual(report["all"]["gain"], 2)
        self.assertEqual(report["all"]["drop"], 1)
        self.assertEqual(report["book"]["a"]["space"]["net"], -1)
        self.assertEqual(report["book"]["b"]["all"]["net"], 1)
        t4 = ref.copy()
        t4[:, 2] = [0, 1, 1, 0, 0]
        parts = recovery(t4, ref, alt, np.array([0, 0, 0, 1, 1]), ["a", "b"])
        self.assertEqual(parts["all"], {"recover_T4_only": 1, "lose_K4_only": 1,
                                        "gain_both_wrong": 1, "lose_both_right": 0})
        self.assertEqual(parts["b"]["gain_both_wrong"], 1)

    def test_only_one_site_changes_and_initialization_matches(self):
        cfg = next(c for c in spot_configs() if c["default_steps"] == 4)
        ref = PolarRWKV7LM(**{k: v for k, v in cfg.items() if k != "name"})
        for site, key in (("f1", "blocks.0.ffn_in_quant"), ("f2", "blocks.0.ffn_mid_quant")):
            model = build_model(site)
            torch.testing.assert_close(model.state_dict(), ref.state_dict(), rtol=0, atol=0)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 634709)
            def describe(m):
                return {n: (q.mode, q.steps, q.rate_target, q.surrogate)
                        for n, q in m.named_modules() if isinstance(q, PolarSpikeQuantizer)}
            before, after = describe(ref), describe(model)
            self.assertEqual(before.keys(), after.keys())
            self.assertEqual([n for n in before if before[n] != after[n]], [key])
            self.assertEqual(before[key][2:], after[key][2:])
            self.assertEqual(after[key][:2], ("signed" if site == "f1" else "binary_sq", 4))

    def test_legacy_payload_with_k4_event_and_mask(self):
        torch.manual_seed(13)
        mask = torch.tensor([[True, True, False, True]]).expand(8, -1)
        for mode, power, levels in (("signed", "spot", 4), ("binary_sq", "pot", 5)):
            q = FirstEventT4(mode)
            ref = PolarSpikeQuantizer(power, steps=levels, surrogate="mode_matched")
            old = PolarSpikeQuantizer(mode, steps=4, surrogate="mode_matched")
            x = torch.randn(8, 4, 128, requires_grad=True)
            self.assertEqual(q.fit_values([(x, mask)]), ref.fit_values([(x, mask)]))
            old.load_state_dict(q.state_dict())
            codes, event, stats = q(x, mask, diagnostics=True)
            self.assertEqual(stats["steps"], 1)
            self.assertEqual(stats["events"], stats["nz"])
            self.assertAlmostEqual(event[mask].mean().item(), 0.4, delta=0.002)
            self.assertTrue(torch.equal(codes != 0, event.bool()))
            for actual, expected, other in ((codes, old(x, mask)[0], old), (event, ref(x, mask)[1], ref)):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                grad = torch.randn_like(actual)
                dx, dr = torch.autograd.grad(actual, (x, q.rho), grad, retain_graph=True)
                x0, r0 = torch.autograd.grad(expected, (x, other.rho), grad)
                torch.testing.assert_close(dx, x0, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(dr, r0, atol=2e-5, rtol=2e-5)
                self.assertTrue(torch.all(dx[~mask] == 0))
