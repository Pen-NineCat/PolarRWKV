import unittest

import torch

from Benchmarks.ByteLM import ByteLMSplit
from Experiments.budget import build_lm
from Experiments.train_l8_payload_only import PayloadMap, build_model, calibration_digest
from Experiments.train_long_pairs import protocol
from PolarRWKV.v1.quantizer import PolarSpikeQuantizer


class TestPayloadOnly(unittest.TestCase):
    def test_codebook_and_straight_through_gradient(self):
        for source, expected, squared in (
            ([-4, -3, -2, -1, 0, 1, 2, 3, 4], [-8, -4, -2, -1, 0, 1, 2, 4, 8], False),
            ([0, 1, 4, 9, 16], [0, 1, 4, 8, 16], True),
        ):
            codes = torch.tensor(source, dtype=torch.float32, requires_grad=True)
            mapped = PayloadMap.apply(codes, squared)
            torch.testing.assert_close(mapped, torch.tensor(expected, dtype=codes.dtype))
            incoming = torch.arange(len(source), dtype=codes.dtype)
            mapped.backward(incoming)
            torch.testing.assert_close(codes.grad, incoming)

    def test_native_calibration_and_local_event_gradient_are_preserved(self):
        cfg = protocol()["configs"]["T4"]
        shape = dict(seed=2, n_layers=2, width=32, heads=4, ff_width=64)
        baseline = build_lm(cfg, **shape)
        mixed = build_model(cfg, **shape)
        tokens = torch.arange(64).reshape(4, 16) + 3
        valid = torch.ones_like(tokens, dtype=torch.bool)
        data = ByteLMSplit(name="cal", inputs=tokens, targets=tokens, valid_mask=valid, target_mask=valid,
                           work_names=("cal",), work_window_counts=(4,))
        baseline.calibrate(data, max_windows=4, batch_size=2)
        mixed.calibrate(data, max_windows=4, batch_size=2)
        self.assertEqual(calibration_digest(baseline), mixed.calibrated_state_sha256)
        for a, b in zip(baseline.state_dict().values(), mixed.state_dict().values()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        q0, q1 = baseline.embed_quant, mixed.embed_quant
        self.assertIsInstance(q1, PolarSpikeQuantizer)
        x = torch.randn(2, 16, 32)
        u = x.clone().requires_grad_()
        v = x.clone().requires_grad_()
        codes0, events0, _ = q0(u, valid[:2])
        codes1, events1, _ = q1(v, valid[:2])
        torch.testing.assert_close(codes1, PayloadMap.apply(codes0, False))
        torch.testing.assert_close(events0, events1, rtol=0, atol=0)
        (codes0.sum() + events0.sum()).backward()
        (codes1.sum() + events1.sum()).backward()
        torch.testing.assert_close(u.grad, v.grad, rtol=0, atol=0)
        torch.testing.assert_close(q0.rho.grad, q1.rho.grad, rtol=0, atol=0)
