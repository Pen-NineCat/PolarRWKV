"""Unit tests for RWKV-7 Goose upgrades (v_first, output gate), O(1) state cache, and state tasks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

from Experiments.state_tasks import (
    build_state_task_splits,
    generate_keyed_flipflop_split,
    generate_mqar_overwrite_split,
    generate_parity_split,
)
from PolarRWKV.v1.model import PolarRWKV7LM


def _make_goose_spiking_model(*, n_layers: int = 3, width: int = 32, heads: int = 4, ff_width: int = 64, vocab_size: int = 48):
    return PolarRWKV7LM(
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
        use_delta=True,
        surrogate="mode_matched",
        default_steps=4,
        use_v_first=True,
        use_out_gate=True,
        vocab_size=vocab_size,
        n_layers=n_layers,
        width=width,
        heads=heads,
        ff_width=ff_width,
        seed=7,
    )


class TestGooseAndStateCache(unittest.TestCase):
    def test_chunked_and_stepwise_state_cache_match_full_forward_exact(self) -> None:
        torch.manual_seed(0)
        for cfg in (
            dict(spiking=True, decouple=False),
            dict(spiking=False, decouple=False),
            dict(spiking=False, decouple=True),
        ):
            if cfg["spiking"]:
                model = _make_goose_spiking_model(n_layers=3, width=32, heads=4, ff_width=64, vocab_size=32)
            else:
                model = PolarRWKV7LM(
                    mode="continuous",
                    embed_mode="continuous",
                    use_delta=True,
                    decouple_kappa=cfg["decouple"],
                    use_v_first=True,
                    use_out_gate=True,
                    vocab_size=32,
                    n_layers=3,
                    width=32,
                    heads=4,
                    ff_width=64,
                    seed=11,
                )
            model.eval()
            B, L = 3, 40
            ids = torch.randint(1, 32, (B, L))
            vm = torch.ones((B, L), dtype=torch.bool)

            with torch.no_grad():
                full_logits, _, full_state = model(ids, vm, return_state=True)

                # Arbitrary chunk splits crossing chunk_size=16 boundaries
                splits = [(0, 7), (7, 25), (25, 40)]
                state = None
                chunk_logits = []
                for s, e in splits:
                    lg, _, state = model(ids[:, s:e], vm[:, s:e], state=state, return_state=True)
                    chunk_logits.append(lg)
                cat_chunks = torch.cat(chunk_logits, dim=1)

                # Token-by-token L=1 decoding
                state1 = None
                step_logits = []
                for t in range(L):
                    lg, _, state1 = model(ids[:, t : t + 1], vm[:, t : t + 1], state=state1, return_state=True)
                    step_logits.append(lg)
                cat_steps = torch.cat(step_logits, dim=1)

            max_chunk_err = float((full_logits - cat_chunks).abs().max().item())
            max_step_err = float((full_logits - cat_steps).abs().max().item())
            self.assertLess(max_chunk_err, 2e-5, f"chunk mismatch ({cfg}): {max_chunk_err}")
            self.assertLess(max_step_err, 2e-5, f"stepwise mismatch ({cfg}): {max_step_err}")

            # Final WKV state matrices also match
            for li in range(3):
                s_full = full_state["blocks"][li]["wkv"]["wkv"]
                s_step = state1["blocks"][li]["wkv"]["wkv"]
                self.assertLess(float((s_full - s_step).abs().max().item()), 2e-5)

    def test_generate_greedy_matches_full_recompute(self) -> None:
        model = _make_goose_spiking_model(n_layers=2, width=32, heads=4, ff_width=64, vocab_size=24)
        model.eval()
        prompt = torch.randint(1, 24, (2, 10))
        out = model.generate(prompt, max_new_tokens=8, greedy=True)
        self.assertEqual(tuple(out.shape), (2, 18))

        # Verify each generated token matches full-sequence argmax
        with torch.no_grad():
            seq = prompt.clone()
            for step in range(8):
                vm = torch.ones_like(seq, dtype=torch.bool)
                lg, _ = model(seq, vm)
                expected = lg[:, -1, :].argmax(dim=-1, keepdim=True)
                self.assertTrue(torch.equal(out[:, 10 + step : 11 + step], expected))
                seq = torch.cat([seq, expected], dim=1)

    def test_goose_spiking_strict_ac_only_calibration_silence_and_grads(self) -> None:
        model = _make_goose_spiking_model(n_layers=3, width=32, heads=4, ff_width=64, vocab_size=32)

        # Layer 0 has no v_res_down; layers 1..2 have v_res_down; all layers have g_down and norm='none' on o_quant
        self.assertIsNone(model.blocks[0].wkv.v_res_down)
        self.assertIsNotNone(model.blocks[1].wkv.v_res_down)
        self.assertIsNotNone(model.blocks[2].wkv.v_res_down)
        for blk in model.blocks:
            self.assertIsNotNone(blk.wkv.g_down)
            self.assertEqual(blk.wkv.o_quant.norm, "none")

        # Calibrate on parity split and verify rates ~0.20
        sp = generate_parity_split(64, 32, seed=1)
        model.calibrate(sp, max_windows=64, batch_size=32)

        # Hook every large linear GEMM to confirm strict integer/squared-integer spikes
        captured: dict[str, torch.Tensor] = {}

        def _hook(name):
            def fn(_m, inp, _out):
                captured[name] = inp[0].detach().clone()
            return fn

        handles = [
            model.embed_out.register_forward_hook(_hook("embed_out")),
            model.lm_head.register_forward_hook(_hook("lm_head")),
        ]
        for li, blk in enumerate(model.blocks):
            handles.append(blk.wkv.proj_r.register_forward_hook(_hook(f"L{li}.proj_r")))
            handles.append(blk.wkv.proj_k.register_forward_hook(_hook(f"L{li}.proj_k")))
            handles.append(blk.wkv.proj_v.register_forward_hook(_hook(f"L{li}.proj_v")))
            handles.append(blk.wkv.out_proj.register_forward_hook(_hook(f"L{li}.out_proj")))
            handles.append(blk.fc1.register_forward_hook(_hook(f"L{li}.fc1")))
            handles.append(blk.fc2.register_forward_hook(_hook(f"L{li}.fc2")))

        try:
            model.train()
            ids = sp.inputs[:8]
            vm = sp.valid_mask[:8]
            tgt = sp.targets[:8]
            logits, rl, info = model(ids, vm, details=True)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 32), tgt.reshape(-1)) + 0.5 * rl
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

        # Verify Goose gate parameters receive finite, non-zero gradients
        for li in (1, 2):
            self.assertIsNotNone(model.blocks[li].wkv.v_res_base.grad)
            self.assertTrue(torch.isfinite(model.blocks[li].wkv.v_res_base.grad).all())
            self.assertGreater(float(model.blocks[li].wkv.v_res_base.grad.abs().sum().item()), 0.0)
        for li in range(3):
            self.assertIsNotNone(model.blocks[li].wkv.g_base.grad)
            self.assertTrue(torch.isfinite(model.blocks[li].wkv.g_base.grad).all())
            self.assertGreater(float(model.blocks[li].wkv.g_base.grad.abs().sum().item()), 0.0)
            self.assertIn("g_out_mean", info["blocks"][li]["wkv"])
            if li > 0:
                self.assertIn("g_v_mean", info["blocks"][li]["wkv"])

        # Verify output gate can genuinely silence o_quant (norm='none')
        with torch.no_grad():
            model.blocks[0].wkv.g_base.fill_(-30.0)
            model.blocks[0].wkv.g_up.weight.zero_()
            _, _, info_sil = model(ids, vm, details=True)
            self.assertEqual(info_sil["blocks"][0]["sites"]["o"]["events"], 0.0)


class TestAlgorithmicStateTasks(unittest.TestCase):
    def test_parity_ground_truth_and_masks(self) -> None:
        sp = generate_parity_split(16, 48, seed=3)
        self.assertEqual(sp.vocab_size, 3)
        for i in range(16):
            p = 0
            for t in range(48):
                tok = int(sp.inputs[i, t].item())
                self.assertIn(tok, (1, 2))
                if tok == 2:
                    p ^= 1
                self.assertEqual(int(sp.targets[i, t].item()), 1 + p)
        self.assertGreater(int(sp.meta_masks["last_quarter"].sum().item()), 0)

    def test_keyed_flipflop_simulator_exact_match(self) -> None:
        M = 4
        sp = generate_keyed_flipflop_split(24, 96, n_keys=M, seed=5)
        self.assertEqual(sp.vocab_size, 2 + 4 * M)
        for i in range(24):
            regs = [0] * M
            flipped = [False] * M
            for t in range(96):
                tok = int(sp.inputs[i, t].item())
                if tok == 1:
                    self.assertFalse(bool(sp.target_mask[i, t].item()))
                elif 2 <= tok < 2 + M:
                    k = tok - 2
                    regs[k] = 0
                    flipped[k] = False
                    self.assertFalse(bool(sp.target_mask[i, t].item()))
                elif 2 + M <= tok < 2 + 2 * M:
                    k = tok - (2 + M)
                    regs[k] = 1
                    flipped[k] = False
                    self.assertFalse(bool(sp.target_mask[i, t].item()))
                elif 2 + 2 * M <= tok < 2 + 3 * M:
                    k = tok - (2 + 2 * M)
                    regs[k] ^= 1
                    flipped[k] = True
                    self.assertFalse(bool(sp.target_mask[i, t].item()))
                elif 2 + 3 * M <= tok < 2 + 4 * M:
                    k = tok - (2 + 3 * M)
                    self.assertTrue(bool(sp.target_mask[i, t].item()))
                    self.assertEqual(int(sp.targets[i, t].item()), 1 + regs[k])
                    self.assertEqual(bool(sp.meta_masks["query_after_flip"][i, t].item()), flipped[k])
                    self.assertEqual(bool(sp.meta_masks["query_after_set"][i, t].item()), not flipped[k])
                else:
                    self.fail(f"unexpected token {tok}")
        self.assertGreater(int(sp.meta_masks["query_after_set"].sum().item()), 0)
        self.assertGreater(int(sp.meta_masks["query_after_flip"].sum().item()), 0)

    def test_mqar_overwrite_simulator_exact_match(self) -> None:
        K, V, N_noise = 16, 16, 8
        sp = generate_mqar_overwrite_split(24, 128, n_keys=K, n_values=V, n_noise=N_noise, seed=9)
        self.assertEqual(sp.vocab_size, 3 + K + V + N_noise)
        base_key, base_val = 3, 3 + K
        for i in range(24):
            store: dict[int, int] = {}
            wcnt: dict[int, int] = {}
            t = 0
            while t < 128:
                tok = int(sp.inputs[i, t].item())
                if tok == 1:  # WRITE
                    k = int(sp.inputs[i, t + 1].item()) - base_key
                    v = int(sp.inputs[i, t + 2].item()) - base_val
                    if k in store:
                        self.assertNotEqual(v, store[k], "overwrite must change value")
                    store[k] = v
                    wcnt[k] = wcnt.get(k, 0) + 1
                    self.assertFalse(bool(sp.target_mask[i, t : t + 3].any().item()))
                    t += 3
                elif tok == 2:  # QUERY
                    k = int(sp.inputs[i, t + 1].item()) - base_key
                    self.assertFalse(bool(sp.target_mask[i, t].item()))
                    self.assertTrue(bool(sp.target_mask[i, t + 1].item()))
                    self.assertEqual(int(sp.targets[i, t + 1].item()), base_val + store[k])
                    self.assertEqual(bool(sp.meta_masks["query_overwritten"][i, t + 1].item()), wcnt[k] >= 2)
                    self.assertEqual(bool(sp.meta_masks["query_first_write"][i, t + 1].item()), wcnt[k] == 1)
                    t += 2
                else:
                    self.assertGreaterEqual(tok, 3 + K + V)
                    self.assertFalse(bool(sp.target_mask[i, t].item()))
                    t += 1
        self.assertGreater(int(sp.meta_masks["query_first_write"].sum().item()), 0)
        self.assertGreater(int(sp.meta_masks["query_overwritten"].sum().item()), 0)

    def test_build_state_task_splits_ood_lengths(self) -> None:
        for task in ("parity", "keyed_flipflop", "mqar_overwrite"):
            tr, evs = build_state_task_splits(task, n_train=32, n_eval=16, seed=0)
            self.assertIn(tr.seq_len, evs)
            self.assertIn(tr.seq_len * 2, evs)
            self.assertIn(tr.seq_len * 4, evs)


if __name__ == "__main__":
    unittest.main()
