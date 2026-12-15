"""End-to-end unit tests for PolarRWKV7LM: strict spike GEMMs, causality, calibration & parity."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from Benchmarks.ByteLM import ByteLMSplit
from Experiments.train_lm import evaluate_rwkv, get_rwkv_arm_configs, make_rwkv_optimizer
from PolarRWKV.v1.model import PolarRWKV7LM


def _synth_split(n: int = 8, seq_len: int = 24) -> ByteLMSplit:
    torch.manual_seed(2026)
    ids = torch.randint(3, 128, (n, seq_len))
    tgt = torch.randint(3, 128, (n, seq_len))
    vm = torch.ones(n, seq_len, dtype=torch.bool)
    vm[0, -4:] = False
    tm = vm.clone()
    return ByteLMSplit(
        name="synth-rwkv7",
        inputs=ids,
        targets=tgt,
        valid_mask=vm,
        target_mask=tm,
        work_names=("w0",),
        work_window_counts={"w0": n},
    )


class TestPolarRWKV7LM(unittest.TestCase):
    def test_all_large_linear_layers_receive_strict_ternary_spikes(self) -> None:
        split = _synth_split(n=4, seq_len=16)
        allowed = {-1.0, 0.0, 1.0}
        for embed_mode in ("stateless", "lif_v3"):
            model = PolarRWKV7LM(
                mode="signed",
                embed_mode=embed_mode,
                use_delta=True,
                n_layers=2,
                width=32,
                heads=4,
                ff_width=64,
                seed=0,
            )
            model.calibrate(split, max_windows=4, batch_size=4)

            checked: list[str] = []
            hooks = []

            def _make_hook(layer_name: str):
                def _pre_hook(_mod, inp):
                    x = inp[0]
                    vals = set(torch.unique(x.detach()).tolist())
                    self.assertTrue(
                        vals.issubset(allowed),
                        f"{embed_mode}:{layer_name} received non-ternary input values: {vals}",
                    )
                    checked.append(layer_name)

                return _pre_hook

            assert model.embed_out is not None
            hooks.append(model.embed_out.register_forward_pre_hook(_make_hook("embed_out")))
            hooks.append(model.lm_head.register_forward_pre_hook(_make_hook("lm_head")))
            for i, blk in enumerate(model.blocks):
                for sub_name, mod in (
                    (f"L{i}.proj_r", blk.wkv.proj_r),
                    (f"L{i}.proj_k", blk.wkv.proj_k),
                    (f"L{i}.proj_v", blk.wkv.proj_v),
                    (f"L{i}.out_proj", blk.wkv.out_proj),
                    (f"L{i}.fc1", blk.fc1),
                    (f"L{i}.fc2", blk.fc2),
                ):
                    hooks.append(mod.register_forward_pre_hook(_make_hook(sub_name)))

            try:
                with torch.no_grad():
                    model(split.inputs, split.valid_mask)
            finally:
                for h in hooks:
                    h.remove()
            self.assertEqual(len(checked), 2 + 2 * 6)

    def test_ladder_causality_mask_isolation_calibration_and_finite_grads(self) -> None:
        split = _synth_split(n=8, seq_len=24)
        arms = get_rwkv_arm_configs("rwkv7_ladder")
        self.assertEqual(len(arms), 5)

        for cfg in arms:
            model = PolarRWKV7LM(
                mode=cfg["mode"],
                embed_mode=cfg["embed_mode"],
                use_delta=cfg["use_delta"],
                n_layers=2,
                width=32,
                heads=4,
                ff_width=64,
                seed=0,
            )
            model.calibrate(split, max_windows=8, batch_size=4)

            # 1. Exact causal prefix invariance & valid_mask isolation
            with torch.no_grad():
                ids2 = split.inputs[:2].clone()
                vm2 = split.valid_mask[:2].clone()
                full_l, _ = model(ids2, vm2)
                pref_l, _ = model(ids2[:, :11], vm2[:, :11])
                torch.testing.assert_close(pref_l, full_l[:, :11], rtol=1e-5, atol=1e-5)

                ids_mut = ids2.clone()
                ids_mut[0, -4:] = 101  # masked-out tail tokens
                mut_l, _ = model(ids_mut, vm2)
                torch.testing.assert_close(mut_l[0, :-4], full_l[0, :-4], rtol=1e-5, atol=1e-5)

            # 2. Calibration check & zero-dead-zone surrogate check
            ev = evaluate_rwkv(model, split, torch.device("cpu"), max_windows=8, collect_details=True)
            if cfg["mode"] != "continuous":
                for sname, sdict in ev["sites"].items():
                    self.assertAlmostEqual(sdict["rate"], 0.20, delta=0.04, msg=f"{cfg['name']}:{sname}")
                    self.assertEqual(sdict["surr_zero_frac"], 0.0)
                    self.assertGreater(sdict["mid_band_grad_mean"], 0.10)

            # 3. End-to-end backward pass finite & non-zero
            opt = make_rwkv_optimizer(model, lr=2e-3, weight_decay=0.01)
            opt.zero_grad(set_to_none=True)
            logits, rl = model(split.inputs[:4], split.valid_mask[:4])
            ce = F.cross_entropy(logits.reshape(-1, model.vocab_size), split.targets[:4].reshape(-1))
            (ce + 0.5 * rl).backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            self.assertGreater(float(grad_norm.item()), 0.0)
            opt.step()

    def test_l4_param_count_matches_transformer_champion_budget(self) -> None:
        # L=4, width=128, heads=4, ff_width=256 should sit near the 635,968 Transformer budget
        m_s = PolarRWKV7LM(mode="signed", embed_mode="lif_v3", use_delta=True, n_layers=4, width=128, heads=4, ff_width=256)
        n_params = sum(p.numel() for p in m_s.parameters() if p.requires_grad)
        self.assertGreater(n_params, 580_000)
        self.assertLess(n_params, 680_000)

    def test_silent_zero_vector_norm_gradient_is_bounded(self) -> None:
        from PolarRWKV.v1.quantizer import rmsnorm_last, stdnorm_last

        z = torch.zeros((2, 4, 16), requires_grad=True)
        vm = torch.ones((2, 4), dtype=torch.bool)
        w = torch.randn_like(z)
        (stdnorm_last(z, vm) * w).sum().backward()
        assert z.grad is not None
        self.assertTrue(z.grad.isfinite().all())
        self.assertLess(float(z.grad.abs().max().item()), 10.0)

        z2 = torch.zeros((2, 4, 16), requires_grad=True)
        (rmsnorm_last(z2, vm) * w).sum().backward()
        assert z2.grad is not None
        self.assertTrue(z2.grad.isfinite().all())
        self.assertLess(float(z2.grad.abs().max().item()), 10.0)

    def test_bs_ablation_arms_equal_params_mixed_modes_and_causality(self) -> None:
        split = _synth_split(n=4, seq_len=24)
        arms = get_rwkv_arm_configs("rwkv7_bs_ablation")
        self.assertEqual(len(arms), 6)
        ref_params = None
        for cfg in arms:
            m = PolarRWKV7LM(
                mode=cfg["mode"],
                rk_mode=cfg.get("rk_mode"),
                v_mode=cfg.get("v_mode"),
                ffn_mode=cfg.get("ffn_mode"),
                embed_mode=cfg["embed_mode"],
                surrogate=cfg["surrogate"],
                use_delta=cfg["use_delta"],
                n_layers=2,
                width=32,
                heads=4,
                ff_width=64,
                seed=0,
            )
            np_ = sum(p.numel() for p in m.parameters() if p.requires_grad)
            if ref_params is None:
                ref_params = np_
            else:
                self.assertEqual(np_, ref_params)
            m.calibrate(split, max_windows=4, batch_size=4)
            with torch.no_grad():
                full_l, _ = m(split.inputs[:2], split.valid_mask[:2])
                pref_l, _ = m(split.inputs[:2, :11], split.valid_mask[:2, :11])
                torch.testing.assert_close(pref_l, full_l[:, :11], rtol=1e-5, atol=1e-5)
            logits, rl = m(split.inputs[:2], split.valid_mask[:2])
            (logits.sum() + 0.5 * rl).backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            self.assertGreater(float(gn.item()), 0.0)

    def test_rk_matched_unbound_modes_surrogate_assignment_and_causality(self) -> None:
        split = _synth_split(n=8, seq_len=24)
        arms = get_rwkv_arm_configs("rwkv7_rk_matched_core")
        self.assertEqual([a["name"] for a in arms], ["rwkv7:rB_kS_matched", "rwkv7:rB_kB_matched"])

        for cfg in arms:
            m = PolarRWKV7LM(
                mode=cfg["mode"],
                r_mode=cfg.get("r_mode"),
                k_mode=cfg.get("k_mode"),
                v_mode=cfg.get("v_mode"),
                ffn_mode=cfg.get("ffn_mode"),
                embed_mode=cfg["embed_mode"],
                surrogate=cfg["surrogate"],
                use_delta=cfg["use_delta"],
                n_layers=2,
                width=32,
                heads=4,
                ff_width=64,
                seed=0,
            )
            # Verify mode-matched surrogate assignment on every quantizer
            assert m.embed_quant is not None
            self.assertEqual(m.embed_quant.mode, "signed")
            self.assertEqual(m.embed_quant.surrogate, "tri_unit")
            self.assertEqual(m.deep_quant.mode, "signed")
            self.assertEqual(m.deep_quant.surrogate, "tri_unit")
            for blk in m.blocks:
                self.assertEqual(blk.in_quant.surrogate, "tri_unit")
                self.assertEqual(blk.ffn_in_quant.surrogate, "tri_unit")
                self.assertEqual(blk.ffn_mid_quant.surrogate, "tri_unit")
                self.assertEqual(blk.wkv.v_quant.surrogate, "tri_unit")
                self.assertEqual(blk.wkv.o_quant.surrogate, "tri_unit")
                self.assertEqual(blk.wkv.r_quant.mode, "binary")
                self.assertEqual(blk.wkv.r_quant.surrogate, "atan")
                if cfg["name"] == "rwkv7:rB_kS_matched":
                    self.assertEqual(blk.wkv.k_quant.mode, "signed")
                    self.assertEqual(blk.wkv.k_quant.surrogate, "tri_unit")
                else:
                    self.assertEqual(blk.wkv.k_quant.mode, "binary")
                    self.assertEqual(blk.wkv.k_quant.surrogate, "atan")

            m.calibrate(split, max_windows=8, batch_size=4)
            ev = evaluate_rwkv(m, split, torch.device("cpu"), max_windows=8, collect_details=True)
            # r must be non-negative (atan -> zero dead zone)
            self.assertEqual(ev["sites"]["r"]["neg_share"], 0.0)
            self.assertEqual(ev["sites"]["r"]["surr_zero_frac"], 0.0)
            if cfg["name"] == "rwkv7:rB_kS_matched":
                self.assertGreater(ev["sites"]["k"]["neg_share"], 0.25)
                self.assertGreater(ev["sites"]["k"]["surr_zero_frac"], 0.30)
            else:
                self.assertEqual(ev["sites"]["k"]["neg_share"], 0.0)
                self.assertEqual(ev["sites"]["k"]["surr_zero_frac"], 0.0)
            # Signed sites must use tri_unit (non-zero silent band)
            self.assertGreater(ev["sites"]["v"]["surr_zero_frac"], 0.30)

            # Exact causal prefix invariance
            with torch.no_grad():
                full_l, _ = m(split.inputs[:2], split.valid_mask[:2])
                pref_l, _ = m(split.inputs[:2, :11], split.valid_mask[:2, :11])
                torch.testing.assert_close(pref_l, full_l[:, :11], rtol=1e-5, atol=1e-5)

            # Backward pass finite & non-zero
            logits, rl = m(split.inputs[:4], split.valid_mask[:4])
            (logits.sum() + 0.5 * rl).backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            self.assertGreater(float(gn.item()), 0.0)

    def test_key_recovery_channel_rate_balance_and_rk_per_channel_calibration(self) -> None:
        from PolarRWKV.v1.quantizer import rate_loss

        # 1. Exact algebraic identity: global + 1.0 * Var_c == mean_c((r_c - target)^2)
        ev = torch.tensor(
            [[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]],  # ch0=0.75, ch1=0.00 -> mean=0.375
            dtype=torch.float32,
        )
        vm = torch.ones((1, 4), dtype=torch.bool)
        rl_bal = rate_loss(ev, vm, target=0.20, ch_balance_weight=1.0)
        expected = 0.5 * ((0.75 - 0.20) ** 2 + (0.00 - 0.20) ** 2)
        self.assertAlmostEqual(float(rl_bal.item()), expected, places=6)

        # 2. Per-channel calibration gives uniform ~0.20 firing across channels & exact causality
        split = _synth_split(n=8, seq_len=24)
        cfg = get_rwkv_arm_configs("rwkv7_key_recovery_main")[0]
        m = PolarRWKV7LM(
            mode=cfg["mode"],
            r_mode=cfg["r_mode"],
            k_mode=cfg["k_mode"],
            v_mode=cfg["v_mode"],
            ffn_mode=cfg["ffn_mode"],
            embed_mode=cfg["embed_mode"],
            surrogate=cfg["surrogate"],
            use_delta=cfg["use_delta"],
            rk_per_channel=cfg["rk_per_channel"],
            ch_balance_weight=cfg["ch_balance_weight"],
            n_layers=2,
            width=32,
            heads=4,
            ff_width=64,
            seed=0,
        )
        for blk in m.blocks:
            self.assertEqual(tuple(blk.wkv.r_quant.rho.shape), (4, 8))
            self.assertIsNotNone(blk.wkv.r_quant.center_bias)
            self.assertEqual(tuple(blk.wkv.k_quant.rho.shape), (4, 8))
            self.assertIsNotNone(blk.wkv.k_quant.center_bias)
        m.calibrate(split, max_windows=8, batch_size=4)

        with torch.no_grad():
            full_l, _ = m(split.inputs[:2], split.valid_mask[:2])
            pref_l, _ = m(split.inputs[:2, :11], split.valid_mask[:2, :11])
            torch.testing.assert_close(pref_l, full_l[:, :11], rtol=1e-5, atol=1e-5)

        opt = make_rwkv_optimizer(m, lr=2e-3, weight_decay=0.01)
        opt.zero_grad(set_to_none=True)
        logits, rl = m(split.inputs[:4], split.valid_mask[:4])
        (logits.sum() + 0.5 * rl).backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        self.assertGreater(float(gn.item()), 0.0)
        opt.step()

    def test_decoupled_kappa_matched_strict_spikes_and_causality(self) -> None:
        split = _synth_split(n=8, seq_len=24)
        cfg = get_rwkv_arm_configs("rwkv7_decp_matched")[0]
        m = PolarRWKV7LM(
            mode=cfg["mode"],
            r_mode=cfg["r_mode"],
            k_mode=cfg["k_mode"],
            v_mode=cfg["v_mode"],
            ffn_mode=cfg["ffn_mode"],
            embed_mode=cfg["embed_mode"],
            surrogate=cfg["surrogate"],
            use_delta=cfg["use_delta"],
            decouple_kappa=cfg["decouple_kappa"],
            n_layers=2,
            width=32,
            heads=4,
            ff_width=64,
            seed=0,
        )
        for blk in m.blocks:
            self.assertIsNotNone(blk.wkv.proj_kap)
            self.assertIsNotNone(blk.wkv.kap_quant)
            self.assertEqual(blk.wkv.kap_quant.mode, "binary")
            self.assertEqual(blk.wkv.kap_quant.surrogate, "atan")

        m.calibrate(split, max_windows=8, batch_size=4)
        ev = evaluate_rwkv(m, split, torch.device("cpu"), max_windows=8, collect_details=True)
        self.assertIn("kap", ev["sites"])
        self.assertEqual(ev["sites"]["kap"]["neg_share"], 0.0)
        self.assertEqual(ev["sites"]["kap"]["surr_zero_frac"], 0.0)
        self.assertAlmostEqual(ev["sites"]["kap"]["rate"], 0.20, delta=0.04)

        with torch.no_grad():
            full_l, _ = m(split.inputs[:2], split.valid_mask[:2])
            pref_l, _ = m(split.inputs[:2, :11], split.valid_mask[:2, :11])
            torch.testing.assert_close(pref_l, full_l[:, :11], rtol=1e-5, atol=1e-5)

        logits, rl = m(split.inputs[:4], split.valid_mask[:4])
        (logits.sum() + 0.5 * rl).backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        self.assertGreater(float(gn.item()), 0.0)

    def test_gap_decomp_mece_site_partition_and_causality(self) -> None:
        split = _synth_split(n=8, seq_len=24)
        arms = get_rwkv_arm_configs("rwkv7_gap_decomp")
        self.assertEqual([a["name"] for a in arms], ["gap:cont_rk", "gap:cont_vo", "gap:cont_ffn", "gap:cont_resid"])

        expected_continuous = {
            "gap:cont_rk": {"r", "k"},
            "gap:cont_vo": {"v", "o"},
            "gap:cont_ffn": {"f1", "f2"},
            "gap:cont_resid": {"E", "in", "D"},
        }
        all_sites = {"E", "in", "r", "k", "v", "o", "f1", "f2", "D"}

        for cfg in arms:
            m = PolarRWKV7LM(
                mode=cfg["mode"],
                r_mode=cfg["r_mode"],
                k_mode=cfg["k_mode"],
                v_mode=cfg["v_mode"],
                o_mode=cfg["o_mode"],
                in_mode=cfg["in_mode"],
                e_mode=cfg["e_mode"],
                ffn_mode=cfg["ffn_mode"],
                deep_mode=cfg["deep_mode"],
                embed_mode=cfg["embed_mode"],
                surrogate=cfg["surrogate"],
                use_delta=cfg["use_delta"],
                n_layers=2,
                width=32,
                heads=4,
                ff_width=64,
                seed=0,
            )
            m.calibrate(split, max_windows=8, batch_size=4)
            ev = evaluate_rwkv(m, split, torch.device("cpu"), max_windows=8, collect_details=True)
            spiking_sites = set(ev["sites"].keys())
            self.assertEqual(spiking_sites, all_sites - expected_continuous[cfg["name"]], msg=cfg["name"])
            if cfg["name"] == "gap:cont_rk":
                self.assertFalse(m.blocks[0].wkv.is_spike)
            else:
                self.assertTrue(m.blocks[0].wkv.is_spike)

            with torch.no_grad():
                full_l, _ = m(split.inputs[:2], split.valid_mask[:2])
                pref_l, _ = m(split.inputs[:2, :11], split.valid_mask[:2, :11])
                torch.testing.assert_close(pref_l, full_l[:, :11], rtol=1e-5, atol=1e-5)

            logits, rl = m(split.inputs[:4], split.valid_mask[:4])
            (logits.sum() + 0.5 * rl).backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            self.assertGreater(float(gn.item()), 0.0)

    def test_ffn_decomp_f1_vs_f2_isolation_and_causality(self) -> None:
        split = _synth_split(n=8, seq_len=24)
        arms = get_rwkv_arm_configs("rwkv7_ffn_decomp")
        self.assertEqual([a["name"] for a in arms], ["gap:cont_f1", "gap:cont_f2"])
        all_sites = {"E", "in", "r", "k", "v", "o", "f1", "f2", "D"}
        expected_cont = {"gap:cont_f1": {"f1"}, "gap:cont_f2": {"f2"}}

        for cfg in arms:
            m = PolarRWKV7LM(
                mode=cfg["mode"],
                r_mode=cfg["r_mode"],
                k_mode=cfg["k_mode"],
                v_mode=cfg["v_mode"],
                o_mode=cfg["o_mode"],
                in_mode=cfg["in_mode"],
                e_mode=cfg["e_mode"],
                ffn_mode=cfg["ffn_mode"],
                f1_mode=cfg["f1_mode"],
                f2_mode=cfg["f2_mode"],
                deep_mode=cfg["deep_mode"],
                embed_mode=cfg["embed_mode"],
                surrogate=cfg["surrogate"],
                use_delta=cfg["use_delta"],
                n_layers=2,
                width=32,
                heads=4,
                ff_width=64,
                seed=0,
            )
            m.calibrate(split, max_windows=8, batch_size=4)
            ev = evaluate_rwkv(m, split, torch.device("cpu"), max_windows=8, collect_details=True)
            self.assertEqual(set(ev["sites"].keys()), all_sites - expected_cont[cfg["name"]], msg=cfg["name"])
            with torch.no_grad():
                full_l, _ = m(split.inputs[:2], split.valid_mask[:2])
                pref_l, _ = m(split.inputs[:2, :11], split.valid_mask[:2, :11])
                torch.testing.assert_close(pref_l, full_l[:, :11], rtol=1e-5, atol=1e-5)
            logits, rl = m(split.inputs[:4], split.valid_mask[:4])
            (logits.sum() + 0.5 * rl).backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            self.assertGreater(float(gn.item()), 0.0)

    def test_mstep_integer_and_squared_spikes_exact_values_calibration_and_causality(self) -> None:
        from PolarRWKV.v1.quantizer import multi_binary_spike, multi_signed_spike

        # 1. Exact integer sets & non-zero gradient on silent channels for binary_sq
        u = torch.tensor([-1.5, -0.3, 0.5, 1.2, 2.5, 3.3, 4.9], requires_grad=True)
        s_sq = multi_binary_spike(u, steps=4, squared=True, surrogate="atan", alpha=2.0)
        torch.testing.assert_close(s_sq.detach(), torch.tensor([0.0, 0.0, 0.0, 1.0, 4.0, 9.0, 16.0]))
        s_sq.sum().backward()
        assert u.grad is not None
        self.assertTrue((u.grad > 0.0).all(), f"expected non-zero atan grad everywhere, got {u.grad}")

        u2 = torch.tensor([-4.5, -2.1, -0.4, 0.4, 1.1, 3.8], requires_grad=True)
        s_bi = multi_signed_spike(u2, steps=4, surrogate="tri_unit", alpha=2.0)
        torch.testing.assert_close(s_bi.detach(), torch.tensor([-4.0, -2.0, 0.0, 0.0, 1.0, 3.0]))
        s_bi.sum().backward()
        assert u2.grad is not None
        # Silent band [-0.5, +0.5] must have exact 0 gradient under tri_unit
        self.assertEqual(float(u2.grad[2].item()), 0.0)
        self.assertEqual(float(u2.grad[3].item()), 0.0)
        self.assertGreater(float(u2.grad[4].item()), 0.0)

        # 2. All 3 rwkv7_mstep_compare arms: exact integer GEMM inputs, step-0 rate calibration, causality, equal params
        split = _synth_split(n=8, seq_len=24)
        arms = get_rwkv_arm_configs("rwkv7_mstep_compare")
        self.assertEqual([a["name"] for a in arms], ["mstep:ffn_T4", "mstep:ffn_T4_sq", "mstep:global_T4"])
        ref_params = None

        for cfg in arms:
            m = PolarRWKV7LM(
                mode=cfg["mode"],
                r_mode=cfg["r_mode"],
                k_mode=cfg["k_mode"],
                v_mode=cfg["v_mode"],
                o_mode=cfg["o_mode"],
                in_mode=cfg["in_mode"],
                e_mode=cfg["e_mode"],
                f1_mode=cfg["f1_mode"],
                f2_mode=cfg["f2_mode"],
                deep_mode=cfg["deep_mode"],
                embed_mode=cfg["embed_mode"],
                surrogate=cfg["surrogate"],
                use_delta=cfg["use_delta"],
                default_steps=cfg["default_steps"],
                f1_steps=cfg["f1_steps"],
                f2_steps=cfg["f2_steps"],
                n_layers=2,
                width=32,
                heads=4,
                ff_width=64,
                seed=0,
            )
            np_ = sum(p.numel() for p in m.parameters() if p.requires_grad)
            if ref_params is None:
                ref_params = np_
            else:
                self.assertEqual(np_, ref_params)
            m.calibrate(split, max_windows=8, batch_size=4)

            # Verify fc2 receives exact integer set ({0..4} or {0,1,4,9,16}) and fc1 receives {-4..+4}
            seen_f1, seen_f2 = set(), set()
            h1 = m.blocks[0].fc1.register_forward_pre_hook(lambda _m, i: seen_f1.update(torch.unique(i[0].detach()).tolist()))
            h2 = m.blocks[0].fc2.register_forward_pre_hook(lambda _m, i: seen_f2.update(torch.unique(i[0].detach()).tolist()))
            try:
                ev = evaluate_rwkv(m, split, torch.device("cpu"), max_windows=8, collect_details=True)
            finally:
                h1.remove()
                h2.remove()

            self.assertTrue(seen_f1.issubset({-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0}), f"{cfg['name']}: {seen_f1}")
            allowed_f2 = {0.0, 1.0, 4.0, 9.0, 16.0} if cfg["f2_mode"] == "binary_sq" else {0.0, 1.0, 2.0, 3.0, 4.0}
            self.assertTrue(seen_f2.issubset(allowed_f2), f"{cfg['name']}: {seen_f2}")
            for sname, sdict in ev["sites"].items():
                self.assertAlmostEqual(sdict["rate"], 0.20, delta=0.05, msg=f"{cfg['name']}:{sname}")

            with torch.no_grad():
                full_l, _ = m(split.inputs[:2], split.valid_mask[:2])
                pref_l, _ = m(split.inputs[:2, :11], split.valid_mask[:2, :11])
                torch.testing.assert_close(pref_l, full_l[:, :11], rtol=1e-5, atol=1e-5)

            logits, rl = m(split.inputs[:4], split.valid_mask[:4])
            (logits.sum() + 0.5 * rl).backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            self.assertGreater(float(gn.item()), 0.0)

    def test_hetero_T4_per_site_step_assignment_and_causality(self) -> None:
        split = _synth_split(n=8, seq_len=24)
        arms = get_rwkv_arm_configs("rwkv7_hetero_T4") + get_rwkv_arm_configs("rwkv7_hetero_T2")
        self.assertEqual(
            [a["name"] for a in arms],
            ["hetero:rk1_rest4_sq", "hetero:wkv1_ioffn4_sq", "hetero:wkv2_ffn4_sq", "mstep:global_T2_sq"],
        )
        expected_steps = {
            "hetero:rk1_rest4_sq": {"E": 4, "in": 4, "r": 1, "k": 1, "v": 4, "o": 4, "f1": 4, "f2": 4, "D": 4},
            "hetero:wkv1_ioffn4_sq": {"E": 4, "in": 1, "r": 1, "k": 1, "v": 1, "o": 1, "f1": 4, "f2": 4, "D": 4},
            "hetero:wkv2_ffn4_sq": {"E": 2, "in": 2, "r": 2, "k": 2, "v": 2, "o": 2, "f1": 4, "f2": 4, "D": 2},
            "mstep:global_T2_sq": {"E": 2, "in": 2, "r": 2, "k": 2, "v": 2, "o": 2, "f1": 2, "f2": 2, "D": 2},
        }
        for cfg in arms:
            m = PolarRWKV7LM(
                mode=cfg["mode"],
                r_mode=cfg["r_mode"],
                k_mode=cfg["k_mode"],
                v_mode=cfg["v_mode"],
                o_mode=cfg["o_mode"],
                in_mode=cfg["in_mode"],
                e_mode=cfg["e_mode"],
                f1_mode=cfg["f1_mode"],
                f2_mode=cfg["f2_mode"],
                deep_mode=cfg["deep_mode"],
                embed_mode=cfg["embed_mode"],
                surrogate=cfg["surrogate"],
                use_delta=cfg["use_delta"],
                default_steps=cfg.get("default_steps", 1),
                e_steps=cfg.get("e_steps"),
                in_steps=cfg.get("in_steps"),
                rk_steps=cfg.get("rk_steps"),
                vo_steps=cfg.get("vo_steps"),
                f1_steps=cfg.get("f1_steps"),
                f2_steps=cfg.get("f2_steps"),
                d_steps=cfg.get("d_steps"),
                n_layers=2,
                width=32,
                heads=4,
                ff_width=64,
                seed=0,
            )
            m.calibrate(split, max_windows=8, batch_size=4)
            ev = evaluate_rwkv(m, split, torch.device("cpu"), max_windows=8, collect_details=True)
            for sname, exp_t in expected_steps[cfg["name"]].items():
                self.assertEqual(ev["sites"][sname]["steps"], exp_t, msg=f"{cfg['name']}:{sname}")
            with torch.no_grad():
                full_l, _ = m(split.inputs[:2], split.valid_mask[:2])
                pref_l, _ = m(split.inputs[:2, :11], split.valid_mask[:2, :11])
                torch.testing.assert_close(pref_l, full_l[:, :11], rtol=1e-5, atol=1e-5)
            logits, rl = m(split.inputs[:4], split.valid_mask[:4])
            (logits.sum() + 0.5 * rl).backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            self.assertGreater(float(gn.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
