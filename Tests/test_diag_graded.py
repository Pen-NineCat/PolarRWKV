"""Reference checks for the graded-event audit, independent of saved checkpoints."""

import unittest

import torch

from Diagnostics.diag_graded import metrics, payload_counts
from PolarRWKV.v1.quantizer import PolarSpikeQuantizer


class GradedPayloadTests(unittest.TestCase):
    def test_threshold_sums_and_payload_cost(self):
        # Include exact positive/negative boundaries and saturation.
        x = torch.arange(-5.0, 5.5, 0.5).view(1, 1, -1)
        mask = torch.ones((1, 1), dtype=torch.bool)
        for mode in ("signed", "binary", "binary_sq"):
            with self.subTest(mode=mode):
                q = PolarSpikeQuantizer(mode, steps=4, norm="none")
                codes, events, _ = q(x * q.theta.detach(), mask)
                mag = x.abs() if mode == "signed" else x
                count = sum((mag >= i).int() for i in range(1, 5))
                expected = count.square() if mode == "binary_sq" else count
                if mode == "signed":
                    expected = expected * x.sign()
                self.assertTrue(torch.equal(codes, expected))
                self.assertTrue(torch.equal(events, count / 4))
                hist = payload_counts(codes, mode == "binary_sq").tolist()
                self.assertEqual(hist, torch.bincount(count.flatten(), minlength=5).tolist())
                row = metrics(hist)
                values = [int(v) for v in expected.flatten()]
                self.assertEqual(row["active_frac"], sum(v != 0 for v in values) / len(values))
                self.assertEqual(row["spike_count_mean"], count.sum().item() / len(values))
                self.assertEqual(row["shift_add_per_slot"], sum(v.bit_count() for v in values) / len(values))

    def test_silent_slots_cost_nothing(self):
        row = metrics([8, 0, 0, 0, 0])
        self.assertEqual(row["active_frac"], 0)
        self.assertEqual(row["shift_add_per_slot"], 0)
