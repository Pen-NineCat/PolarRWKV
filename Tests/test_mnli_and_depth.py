"""Unit tests for trailing-padding WY acceleration, depth-scaled init, and PolarRWKV7Classifier."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

from Experiments.train_mnli import _trim_batch
from PolarRWKV.v1.model import PolarRWKV7Classifier
from PolarRWKV.v1.wkv7 import wkv7_recurrence


class TestTrailingPaddingWYAndDepth(unittest.TestCase):
    def test_trailing_padding_wy_exact_forward_backward_and_final_state(self) -> None:
        torch.manual_seed(42)
        B, L, H, dh = 4, 48, 3, 16
        # Strictly trailing ragged padding crossing multiple chunk_size=16 boundaries
        lengths = [5, 19, 36, 48]
        vm_trail = torch.zeros((B, L), dtype=torch.bool)
        for i, ln in enumerate(lengths):
            vm_trail[i, :ln] = True

        # Mid-sequence reset mask (False -> True transition) to ensure fallback still exact
        vm_reset = vm_trail.clone()
        vm_reset[2, 10:14] = False

        for mode_name, vm, use_delta, decouple in (
            ("tied_delta_trail", vm_trail, True, False),
            ("tied_add_trail", vm_trail, False, False),
            ("decp_delta_trail", vm_trail, True, True),
            ("tied_delta_reset", vm_reset, True, False),
            ("decp_delta_reset", vm_reset, True, True),
        ):
            r1 = torch.randn(B, L, H, dh, requires_grad=True)
            k1 = torch.randn(B, L, H, dh, requires_grad=True)
            v1 = torch.randn(B, L, H, dh, requires_grad=True)
            kap1 = torch.randn(B, L, H, dh, requires_grad=True) if decouple else k1
            w1 = torch.sigmoid(torch.randn(B, L, H, dh) + 1.0).detach().requires_grad_(True)
            a1 = (2.0 * torch.sigmoid(torch.randn(B, L, H))).detach().requires_grad_(True)
            bonus1 = torch.randn(H, dh, requires_grad=True)
            init_s1 = torch.randn(B, H, dh, dh, requires_grad=True)

            r2 = r1.detach().clone().requires_grad_(True)
            k2 = k1.detach().clone().requires_grad_(True)
            v2 = v1.detach().clone().requires_grad_(True)
            kap2 = kap1.detach().clone().requires_grad_(True) if decouple else k2
            w2 = w1.detach().clone().requires_grad_(True)
            a2 = a1.detach().clone().requires_grad_(True)
            bonus2 = bonus1.detach().clone().requires_grad_(True)
            init_s2 = init_s1.detach().clone().requires_grad_(True)

            y_wy, _, st_wy = wkv7_recurrence(
                r1, k1, v1, kap1, w1, a1, bonus1, vm,
                use_delta=use_delta, is_spike=False, chunk_size=16,
                init_state=init_s1, return_final_state=True,
            )
            y_seq, _, st_seq = wkv7_recurrence(
                r2, k2, v2, kap2, w2, a2, bonus2, vm,
                use_delta=use_delta, is_spike=False, chunk_size=1,
                init_state=init_s2, return_final_state=True,
            )

            self.assertLess(float((y_wy - y_seq).abs().max().item()), 2e-5, f"{mode_name} fwd mismatch")
            self.assertLess(float((st_wy - st_seq).abs().max().item()), 2e-5, f"{mode_name} state mismatch")

            grad_y = torch.randn_like(y_wy)
            grad_st = torch.randn_like(st_wy)
            (y_wy * grad_y).sum().add((st_wy * grad_st).sum()).backward()
            (y_seq * grad_y).sum().add((st_seq * grad_st).sum()).backward()

            pairs = [(r1, r2), (k1, k2), (v1, v2), (w1, w2), (bonus1, bonus2), (init_s1, init_s2)]
            if use_delta:
                pairs.append((a1, a2))
            if decouple:
                pairs.append((kap1, kap2))
            for t1, t2 in pairs:
                self.assertIsNotNone(t1.grad)
                self.assertIsNotNone(t2.grad)
                self.assertLess(float((t1.grad - t2.grad).abs().max().item()), 8e-5, f"{mode_name} grad mismatch")

    def test_depth_scaled_init_controls_residual_exit_std(self) -> None:
        m_unscaled = PolarRWKV7Classifier(
            vocab_size=64, n_layers=6, width=64, heads=4, ff_width=128, depth_scaled_init=False, seed=0
        )
        m_scaled = PolarRWKV7Classifier(
            vocab_size=64, n_layers=6, width=64, heads=4, ff_width=128, depth_scaled_init=True, seed=0
        )
        expected_ratio = 1.0 / math.sqrt(2.0 * 6)
        r_out = float(m_scaled.blocks[0].wkv.out_proj.weight.detach().std() / m_unscaled.blocks[0].wkv.out_proj.weight.detach().std())
        r_fc2 = float(m_scaled.blocks[0].fc2.weight.detach().std() / m_unscaled.blocks[0].fc2.weight.detach().std())
        self.assertAlmostEqual(r_out, expected_ratio, delta=0.05)
        self.assertAlmostEqual(r_fc2, expected_ratio, delta=0.05)

    def test_l6_goose_classifier_strict_ac_only_trim_invariance_and_grads(self) -> None:
        torch.manual_seed(3)
        model = PolarRWKV7Classifier(
            vocab_size=128,
            num_classes=3,
            num_segments=2,
            n_layers=6,
            width=32,
            heads=4,
            ff_width=64,
            mode="signed",
            r_mode="binary",
            k_mode="binary",
            v_mode="signed",
            o_mode="signed",
            in_mode="signed",
            e_mode="signed",
            f1_mode="signed",
            f2_mode="binary_sq",
            deep_mode="signed",
            embed_mode="stateless",
            surrogate="mode_matched",
            default_steps=4,
            use_v_first=True,
            use_out_gate=True,
            depth_scaled_init=True,
            pair_mode=True,
            seed=5,
        )

        # Build synthetic trailing-padded NLI batch
        B, L = 12, 48
        tok = torch.zeros((B, L), dtype=torch.long)
        vm = torch.zeros((B, L), dtype=torch.bool)
        sg = torch.zeros((B, L), dtype=torch.long)
        pm = torch.zeros((B, L), dtype=torch.bool)
        hm = torch.zeros((B, L), dtype=torch.bool)
        y = torch.randint(0, 3, (B,))
        for i in range(B):
            lp = 8 + (i % 7)
            lh = 6 + (i % 5)
            tok[i, :lp] = torch.randint(3, 128, (lp,))
            tok[i, lp] = 2  # SEP
            tok[i, lp + 1 : lp + 1 + lh] = torch.randint(3, 128, (lh,))
            vm[i, : lp + 1 + lh] = True
            pm[i, :lp] = True
            sg[i, lp + 1 : lp + 1 + lh] = 1
            hm[i, lp + 1 : lp + 1 + lh] = True

        # 1. Calibrate on rows
        model.calibrate_rows(tok, vm, seg_ids=sg, max_rows=B, batch_size=6)

        # 2. Verify _trim_batch produces bit-exact identical logits & rate_loss
        model.eval()
        with torch.no_grad():
            lg_full, rl_full = model(tok, vm, seg_ids=sg, prem_mask=pm, hyp_mask=hm)
            t2, v2, s2, p2, h2 = _trim_batch(tok, vm, sg, pm, hm)
            self.assertLess(t2.shape[1], L)
            lg_trim, rl_trim = model(t2, v2, seg_ids=s2, prem_mask=p2, hyp_mask=h2)
        self.assertLess(float((lg_full - lg_trim).abs().max().item()), 1e-6)
        self.assertLess(float((rl_full - rl_trim).abs().item()), 1e-6)

        # 3. Hook every large linear layer across all 6 layers to confirm 100% strict integer spikes
        captured: dict[str, torch.Tensor] = {}

        def _hook(nm):
            def fn(_m, inp, _out):
                captured[nm] = inp[0].detach().clone()
            return fn

        handles = [model.embed_out.register_forward_hook(_hook("embed_out"))]
        for li, blk in enumerate(model.blocks):
            handles.append(blk.wkv.proj_r.register_forward_hook(_hook(f"L{li}.proj_r")))
            handles.append(blk.wkv.proj_k.register_forward_hook(_hook(f"L{li}.proj_k")))
            handles.append(blk.wkv.proj_v.register_forward_hook(_hook(f"L{li}.proj_v")))
            handles.append(blk.wkv.out_proj.register_forward_hook(_hook(f"L{li}.out_proj")))
            handles.append(blk.fc1.register_forward_hook(_hook(f"L{li}.fc1")))
            handles.append(blk.fc2.register_forward_hook(_hook(f"L{li}.fc2")))

        try:
            model.train()
            logits, rl, info = model(t2, v2, seg_ids=s2, prem_mask=p2, hyp_mask=h2, details=True)
            loss = torch.nn.functional.cross_entropy(logits, y) + 0.5 * rl
            loss.backward()
        finally:
            for h in handles:
                h.remove()

        sq_vals = {0.0, 1.0, 4.0, 9.0, 16.0}
        signed_vals = {-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0}
        for name, ten in captured.items():
            uniq = set(ten.unique().tolist())
            if name.endswith(".fc2"):
                self.assertTrue(uniq.issubset(sq_vals), f"{name} non-squared spikes: {uniq}")
            else:
                self.assertTrue(uniq.issubset(signed_vals), f"{name} non-signed spikes: {uniq}")

        # Verify all 6 layers received finite non-zero gradients including v_first (L1..L5) and g_out (L0..L5)
        self.assertIsNone(model.blocks[0].wkv.v_res_base)
        for li in range(6):
            self.assertTrue(torch.isfinite(model.blocks[li].wkv.g_base.grad).all())
            self.assertGreater(float(model.blocks[li].wkv.g_base.grad.abs().sum().item()), 0.0)
            if li > 0:
                self.assertTrue(torch.isfinite(model.blocks[li].wkv.v_res_base.grad).all())
                self.assertGreater(float(model.blocks[li].wkv.v_res_base.grad.abs().sum().item()), 0.0)
        self.assertEqual(len(info["blocks"]), 6)


if __name__ == "__main__":
    unittest.main()
