"""Independent threshold references and integration checks for graded power codes."""

import math
import unittest

import torch

from Benchmarks.ByteLM import ByteLMSplit
from Experiments.train_lm import evaluate_rwkv, get_rwkv_arm_configs
from Experiments.train_lm_long import evaluate_blocks, get_long_lm_arm_configs
from Experiments.train_state_tasks import get_state_arm_configs
from PolarRWKV.v1.model import PolarRWKV7LM
from PolarRWKV.v1.quantizer import PolarSpikeQuantizer


def reference_peak(z, surrogate, alpha):
    if surrogate == "atan":
        return (alpha / math.pi) / (1 + (alpha * z) ** 2)
    if surrogate == "fast_sigmoid":
        return 0.5 * alpha / (1 + alpha * z.abs()) ** 2
    return (1 - 2 * z.abs()).relu() * (2 if surrogate == "tri_unit" else 1)


class TestPowerCodes(unittest.TestCase):
    def test_goose_and_state_configs(self):
        self.assertEqual(get_state_arm_configs("state_spot"), get_rwkv_arm_configs("rwkv7_spot"))
        ids = torch.arange(3, 83).view(5, 16)
        for arm_set in ("long_lm_spot", "long_lm_spike_only"):
            for cfg in get_long_lm_arm_configs(arm_set, n_layers=2, width=32):
                model = PolarRWKV7LM(n_layers=2, width=32, heads=4, ff_width=64,
                                     **{k: v for k, v in cfg.items() if k != "name"})
                self.assertTrue(model.use_v_first and model.use_out_gate)
                out = evaluate_blocks(model, ids, ids, torch.device("cpu"), batch_size=3, collect_details=True)
                self.assertTrue(0 < out["graded"]["shift_add_per_syn"] <= 2)
                self.assertEqual(out["sites"]["k"]["steps"], 4)
                if arm_set == "long_lm_spot":
                    self.assertNotIn("ac_per_syn", out)
                    self.assertEqual(out["sites"]["f2"]["power_levels"], 5)
                else:
                    self.assertGreater(out["ac_per_syn"], 0)
                    self.assertEqual(out["sites"]["f2"]["steps"], 4)

    def test_thresholds_surrogates_and_theta(self):
        for mode, k in (("spot", 3), ("spot", 4), ("pot", 5)):
            for surrogate in ("tri_unit", "tri_raw", "atan", "fast_sigmoid"):
                with self.subTest(mode=mode, k=k, surrogate=surrogate):
                    alpha = 1.75
                    q = PolarSpikeQuantizer(mode, norm="none", steps=k, surrogate=surrogate,
                                            surr_alpha=alpha).double()
                    u = torch.arange(-7., 7.25, 0.25, dtype=torch.float64).reshape(1, 1, -1)
                    x = (u * q.theta.detach()).requires_grad_()
                    codes, events, stats = q(x, torch.ones(1, 1, dtype=torch.bool), diagnostics=True)
                    scaled = x.detach() / q.theta.detach()
                    z = scaled.abs() if mode == "spot" else scaled
                    sign = scaled.sign() if mode == "spot" else torch.ones_like(z)
                    jumps = [1, 1, 2, 4, 8][:k]
                    ref = sum(jump * (z >= m) for m, jump in enumerate(jumps, 1)) * sign
                    torch.testing.assert_close(codes, ref, rtol=0, atol=0)
                    self.assertTrue(torch.equal(events, ref != 0))
                    self.assertEqual((stats["steps"], stats["power_levels"]), (1, k))
                    dg = sum(jump * reference_peak(z - m, surrogate, alpha)
                             for m, jump in enumerate(jumps, 1))
                    de = sign * reference_peak(z - 1, surrogate, alpha)
                    self.assertEqual(stats["surr_zero_cnt"], int((dg == 0).sum()))
                    for a, b in ((1., 0.), (0., 1.), (0.3, -0.75)):
                        dx, drho = torch.autograd.grad(
                            (a * codes + b * events).sum(), (x, q.rho), retain_graph=True
                        )
                        expected = (a * dg + b * de) / q.theta
                        torch.testing.assert_close(dx, expected)
                        torch.testing.assert_close(drho, -(expected * scaled).sum() * q.rho.sigmoid())

    def test_calibrate_and_mask(self):
        torch.manual_seed(1)
        mask = torch.tensor([[True, True, False, True]]).expand(128, -1)
        for mode in ("spot", "pot"):
            for shape in ((), (2,), (2, 8)):
                with self.subTest(mode=mode, shape=shape):
                    q = PolarSpikeQuantizer(mode, steps=4, param_shape=shape,
                                            norm="none", use_center_bias=len(shape) == 2)
                    x = torch.randn(128, 4, 2, 8).masked_fill(~mask[..., None, None], 99.).requires_grad_()
                    q.fit_values([(x, mask)])
                    codes, events, stats = q(x, mask, diagnostics=True)
                    self.assertAlmostEqual(events[mask].mean().item(), 0.40, delta=0.005)
                    self.assertEqual(stats["denom"], int(mask.sum()) * 16)
                    self.assertEqual(stats["nz"], stats["events"])
                    self.assertEqual(int(torch.count_nonzero(codes[~mask])), 0)
                    (codes + events).sum().backward()
                    self.assertEqual(int(torch.count_nonzero(x.grad[~mask])), 0)
                    self.assertTrue(torch.isfinite(q.rho.grad).all())
                    q.fit_values([(x, mask)], target_rate=0.25)
                    self.assertAlmostEqual(q(x, mask)[1][mask].mean().item(), 0.25, delta=0.005)

    def test_arms_calibration_loss_and_streaming(self):
        torch.manual_seed(3)
        ids = torch.randint(3, 100, (8, 32))
        mask = torch.ones_like(ids, dtype=torch.bool)
        split = ByteLMSplit("spot", ids, ids, mask, mask, ("s",), (8,))
        probe = torch.randint(3, 100, ids.shape)
        for group in ("rwkv7_spot", "rwkv7_spot_pot_rk"):
            for cfg in get_rwkv_arm_configs(group):
                with self.subTest(arm=cfg["name"]):
                    model = PolarRWKV7LM(n_layers=2, width=32, heads=4, ff_width=64,
                                         **{k: v for k, v in cfg.items() if k != "name"})
                    model.calibrate(split)
                    logits, loss, info = model(ids, mask, details=True)
                    stats = {"E": info["embed"], "D": info["deep"]}
                    expected_loss = 0.
                    for sites in [stats] + [b["sites"] for b in info["blocks"]]:
                        for site, row in sites.items():
                            binary = site in ("r", "k") and group == "rwkv7_spot"
                            target = 0.2 if binary else 0.4
                            rate = row["events"] / row["denom"]
                            self.assertAlmostEqual(rate, target, delta=0.03)
                            expected_loss += (rate - target) ** 2
                            if not binary:
                                levels = 5 if site == "f2" else 4 if site in ("r", "k") else cfg["default_steps"]
                                self.assertEqual(row["power_levels"], levels)
                    self.assertAlmostEqual(loss.item(), expected_loss, places=6)
                    (logits.square().mean() + loss).backward()
                    for mod in model.modules():
                        if isinstance(mod, PolarSpikeQuantizer):
                            self.assertTrue(torch.isfinite(mod.rho.grad).all())
                    ev = evaluate_rwkv(model, split, torch.device("cpu"))
                    self.assertEqual(ev["sites"]["f2"]["spike_count_mean"], ev["sites"]["f2"]["active_frac"])
                    if group == "rwkv7_spot_pot_rk":
                        self.assertEqual(ev["graded"]["single_given_active"], 1.0)
                    else:
                        self.assertLess(ev["graded"]["single_given_active"], 1.0)
                    # FP32 calibration data can lie exactly on a hard threshold.
                    # Also check the original calibration sequence at higher precision.
                    with torch.no_grad():
                        for stream, dtype in ((probe, torch.float32), (ids, torch.float64)):
                            model.to(dtype=dtype)
                            full, _ = model(stream, mask)
                            left, _, state = model(stream[:, :16], mask[:, :16], return_state=True)
                            right, _ = model(stream[:, 16:], mask[:, 16:], state=state)
                            torch.testing.assert_close(full, torch.cat((left, right), 1), atol=2e-5, rtol=0)
