import unittest

import torch

from Experiments.budget import build_lm
from Experiments.train_l8_wkv_t4 import SHAPE, configuration
from Experiments.train_long_pairs import protocol
from PolarRWKV.v1.quantizer import PolarSpikeQuantizer


def sites(model):
    return {name: (q.mode, q.steps, q.rate_target, q.surrogate, q.norm)
            for name, q in model.named_modules() if isinstance(q, PolarSpikeQuantizer)}


class TestWKVT4(unittest.TestCase):
    def test_override_v_does_not_leak_to_embedding_or_readout(self):
        cfgs = protocol()["configs"]
        t4 = build_lm(cfgs["T4"], seed=0, **SHAPE)
        budget = build_lm(cfgs["K4_budget"], seed=0, **SHAPE)
        mixed = build_lm(configuration(cfgs), seed=0, **SHAPE)
        q_t4, q_budget, q_mixed = sites(t4), sites(budget), sites(mixed)
        changed = {name for name in q_budget if q_budget[name] != q_mixed[name]}
        expected = {name for name in q_budget if name.split(".")[-1] in
                    {"in_quant", "v_quant", "o_quant"}}
        self.assertEqual(changed, expected)
        self.assertEqual(len(changed), 24)
        for site in changed:
            self.assertEqual(q_mixed[site], q_t4[site], site)
        self.assertEqual(sum(param.numel() for param in mixed.parameters()), 4628645)
        mixed_weights = mixed.state_dict()
        self.assertTrue(all(torch.equal(weight, mixed_weights[key]) for key, weight in t4.state_dict().items()))
