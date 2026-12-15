"""Small deterministic checks for paired scores, separator loss, and frozen readouts."""

import unittest

import numpy as np
import torch

from Diagnostics.diag_spot_gap import compare, paired_blocks
from Diagnostics.diag_spot_probes import recode
from Diagnostics.diag_spot_memory import decompose, state_batch
from Diagnostics.diag_spot_spacing import LF, SPACE, spacing_rows


class TestSpotDiagnostics(unittest.TestCase):
    def test_state_masks_and_interaction_accounting(self):
        one = torch.ones(2, 4)
        state = {"blocks": [{"tm_prev": one, "cm_prev": one,
                              "wkv": {"wkv": one[:, :, None, None], "prev_s_in": None}}] * 4}
        batch = state_batch(state)
        for i, block in enumerate(batch["blocks"]):
            mask = block["wkv"]["wkv"].view(17, 2, -1)[:, 0, 0].tolist()
            self.assertEqual(mask, [0] + [int(bool(s & (1 << i))) for s in range(16)])
            self.assertEqual(block["tm_prev"].view(17, 2, -1)[:, 0, 0].tolist(), [0] + [1]*16)
        # An interaction between L0 and L3 is shared equally in the order average.
        vals = np.array([0] + [2 + 6 * ((s & 9) == 9) for s in range(16)])
        np.testing.assert_allclose(decompose(vals), [2, 3, 0, 0, 3])
        head_batch = state_batch(state, heads=True)
        for i, block in enumerate(head_batch["blocks"]):
            self.assertTrue(block["tm_prev"].eq(1).all())
            matrix = block["wkv"]["wkv"].view(17, 2, 4)
            for head in range(4):
                self.assertEqual((matrix[:, 0, head] == 0).nonzero().flatten().tolist(), [1 + i*4 + head])
            self.assertTrue(torch.equal(matrix[:, 0], matrix[:, 1]))

    def test_whitespace_decomposition_and_merged_argmax(self):
        logits = torch.full((3, 259), -100., dtype=torch.float64)
        logits[:, [LF, SPACE, 100]] = torch.tensor([0.2, 0.3, 0.5 - 0.01], dtype=torch.float64).log()
        rows = spacing_rows(logits, torch.tensor([LF, SPACE, 100]))
        torch.testing.assert_close(rows[:, 2], torch.tensor([0., 0., 1.], dtype=torch.float64))
        torch.testing.assert_close(rows[:, 3], torch.tensor([1., 1., 0.], dtype=torch.float64))
        torch.testing.assert_close(rows[:, 1], -torch.tensor([0.4, 0.6, 1.], dtype=torch.float64).log())
        coarse = -torch.tensor([0.5, 0.5, 0.49], dtype=torch.float64).div(0.99).log()
        torch.testing.assert_close(rows[:, 0], rows[:, 1] + coarse)

    def test_perfect_pair_and_partial_blocks(self):
        ids = np.array([0, 0, 0, 1, 1])
        delta = np.array([[1., -0.5]] * len(ids))
        ci = paired_blocks(delta, ids, block_size=2, draws=30)
        np.testing.assert_allclose(ci, [[1., 1.], [-0.5, -0.5]])
        ref = {"ok": np.array([True, False, False, True, True]),
               "nll": np.ones(5), "conf": np.ones(5) * 0.8}
        alt = {"ok": np.array([False, True, False, True, False]),
               "nll": np.arange(5.), "conf": ref["conf"]}
        result = compare(ref, alt, ids, ["one", "two"], ids, ids)
        self.assertEqual(result["all"]["delta_pp"], -20)
        self.assertEqual(result["all"]["delta_nll"], 1)
        self.assertAlmostEqual(sum(r["contribution"] for r in result["book"].values()), 1)

    def test_crossed_d_preserves_threshold_support(self):
        z = torch.tensor([-7., -2., -1.5, -0.49, 0., 0.5, 1., 1.5, 2., 7.])
        linear, power = recode(z, 0.5)
        self.assertEqual(linear.tolist(), [-4, -4, -3, 0, 0, 1, 2, 3, 4, 4])
        self.assertEqual(power.tolist(), [-8, -8, -4, 0, 0, 1, 2, 4, 8, 8])
