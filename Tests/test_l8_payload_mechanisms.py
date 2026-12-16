import unittest

import torch

from Benchmarks.ByteLM import ByteLMSplit
from Experiments.train_l8_payload_mechanisms import (
    ARMS, CAL, GRAD, RATE, MatchedPayload, MatchedQuantizer, build_model,
    payload_and_event_gradients, plan,
)
from Experiments.train_l8_payload_only import build_model as payload_only
from PolarRWKV.v1.quantizer import _MultiBinarySpikeAndEventV3, _MultiSignedSpikeAndEventV3, _pos_kernel


class TestPayloadMechanisms(unittest.TestCase):
    def test_matched_gradients_against_explicit_thresholds(self):
        for signed, surrogate, codes in ((True, "tri_unit", [0, 1, 2, 4, 8]),
                                          (False, "atan", [0, 1, 4, 8, 16])):
            u = torch.linspace(-5.0, 5.0, 67).requires_grad_()
            levels = torch.arange(1.0, 5.0)
            table = torch.tensor(codes, dtype=u.dtype)
            z = u.detach().abs() if signed else u.detach()
            peaks = _pos_kernel(z.unsqueeze(-1) - levels, surrogate, 2.0)
            for first in (False, True):
                payload, event = MatchedPayload.apply(u, table, levels, table.diff(), signed, first, surrogate, 2.0)
                p, e = payload_and_event_gradients(u, signed, first, surrogate, 2.0, levels, table.diff())
                torch.testing.assert_close(p, (peaks * table.diff()).sum(-1))
                ep = peaks[:, 0] if first else peaks.sum(-1) * 0.25
                torch.testing.assert_close(e, ep * u.sign() if signed else ep)
                grad, = torch.autograd.grad(payload.sum() + 0.3 * event.sum(), u)
                torch.testing.assert_close(grad, (p + 0.3 * e).detach())
            legacy_event = (_MultiSignedSpikeAndEventV3.apply(u, 4, surrogate, 2.0)[1] if signed else
                            _MultiBinarySpikeAndEventV3.apply(u, 4, True, surrogate, 2.0)[1])
            torch.testing.assert_close(torch.autograd.grad(legacy_event.sum(), u)[0],
                                       payload_and_event_gradients(u, signed, False, surrogate, 2.0,
                                                                   levels, table.diff())[1])

    def test_only_the_selected_controls_change(self):
        p = plan()
        shape = dict(seed=0, n_layers=2, width=32, heads=4, ff_width=64)
        models = {a: build_model(p["configs"][a], **shape) for a in ARMS}
        models["old"] = payload_only(p["original"]["configs"]["T4"], **shape)
        x = torch.arange(128).reshape(8, 16) + 3
        valid = torch.ones_like(x, dtype=torch.bool)
        data = ByteLMSplit(name="cal", inputs=x, targets=x, valid_mask=valid, target_mask=valid,
                           work_names=("cal",), work_window_counts=(8,))
        for m in models.values():
            m.calibrate(data, max_windows=8, batch_size=2)
        old, grad, cal, rate = [models[a] for a in ("old", GRAD, CAL, RATE)]
        self.assertEqual(old.calibrated_state_sha256, grad.calibrated_state_sha256)
        self.assertEqual(grad.calibrated_state_sha256, rate.calibrated_state_sha256)
        self.assertNotEqual(grad.calibrated_state_sha256, cal.calibrated_state_sha256)
        for name, value in old.state_dict().items():
            torch.testing.assert_close(value, grad.state_dict()[name], rtol=0, atol=0)
        y0, r0 = old(x, valid, all_valid=True)
        y1, r1 = grad(x, valid, all_valid=True)
        y2, r2 = rate(x, valid, all_valid=True)
        torch.testing.assert_close(y0, y1, rtol=0, atol=0)
        torch.testing.assert_close(y1, y2, rtol=0, atol=0)
        torch.testing.assert_close(r0, r1, rtol=0, atol=0)
        self.assertNotEqual(r1.item(), r2.item())
        self.assertEqual(sum(isinstance(q, MatchedQuantizer) for q in rate.modules()), 12)
