"""Small CPU checks for frozen byte and word diagnostics."""

import unittest
from collections import Counter

import numpy as np
import torch

from Benchmarks.ByteLM import BOS_ID, BYTE_OFFSET, EOS_ID
from Diagnostics.diag_l8_gap import composition, decompose, kind, summarize
from Diagnostics.diag_l8_letters import annotate, word_features
from Diagnostics.diag_l8_reflow import reflow
from Diagnostics.diag_l8_replay import LF, SPACE, features, labels
from Diagnostics.diag_l8_words import index_words


def stream(text):
    return torch.tensor([BOS_ID, *(c + BYTE_OFFSET for c in text.encode()), EOS_ID])


class L8GapTest(unittest.TestCase):
    def test_features_include_ties_and_merged_prediction(self):
        logits = torch.full((1, 3, 259), -20.)
        logits[0, 0, [40, 41]] = 2.
        logits[0, 1, [SPACE, LF]] = 2.
        logits[0, 1, 70] = 2.5
        logits[0, 2, SPACE] = 3.
        logits[0, 2, LF] = 1.
        row = features(logits, torch.tensor([[41, SPACE, LF]]))[0]
        self.assertEqual(row[:, 0].tolist(), [40, 70, SPACE])
        self.assertEqual(row[:, 1].tolist(), [2, 3, 2])
        self.assertEqual(row[:, 3].tolist(), [0., -.5, -2.])
        self.assertEqual(row[:, 4].tolist(), [0., 1., 1.])
        self.assertEqual(row[0, 5], 0.)
        self.assertAlmostEqual(row[1, 5].item(), np.log(2), places=6)

    def test_book_boundaries_and_truncated_words(self):
        docs = [("a", stream("abcde")), ("b", stream("Boat xyz"))]
        target, book = labels(4, docs)
        index = {}
        ids, pos = index_words(docs, 4, index)
        self.assertEqual(pos.tolist(), [1, 2, 3, 4, 1, 2, 3, 4, 0, 1, 2, 3])
        self.assertEqual(ids[3], index[b"abcde"])
        np.testing.assert_array_equal(kind(target, book) == 0, pos >= 2)
        self.assertEqual(len(labels(64, docs)[0]), 15)

    def test_reflow_only_changes_single_separators(self):
        x = stream("one two three\n\nend  here")
        y = reflow(x, 7)
        self.assertEqual(len(x), len(y))
        self.assertEqual(y[8].item(), LF)
        self.assertTrue(torch.equal(y[14:16], x[14:16]))
        self.assertTrue(torch.equal(y[19:21], x[19:21]))
        self.assertTrue(torch.equal((x == LF) | (x == SPACE), (y == LF) | (y == SPACE)))

    def test_frequency_and_offsets(self):
        a = annotate(stream("ABC abc"), word_features(Counter({b"abc": 11})))
        self.assertEqual(a[1].tolist(), [1, 4, 3, 11, 1, 0])
        self.assertEqual(a[6].tolist(), [2, 4, 3, 11, 0, 1])

    def test_exact_contributions_and_unshared_groups(self):
        v = np.array([[1, 0, 0], [-1, 1, 0], [0, 1, 0]])
        t = -v
        left = composition(np.array([0, 0, 1]), v, 3)
        right = composition(np.array([0, 2, 2]), t, 3)
        r = decompose(left, right)
        self.assertAlmostEqual(r["gap_pp"], 100 * (t.mean() - v.mean()))
        self.assertAlmostEqual(r["mix_pp"] + r["within_pp"] + r["exclusive_pp"], r["gap_pp"])
        self.assertAlmostEqual(summarize(v, slice(0, 1))["contribution"] +
                               summarize(v, slice(1, 3))["contribution"], v.mean() * 100)
