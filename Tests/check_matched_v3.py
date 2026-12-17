"""Standalone checks for the private CUDA extension. Run with -m Tests.check_matched_v3."""
from collections import Counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from Diagnostics.diag_l8_matched_v3 import MatchedCUDA, backend, base, build, step


class CountOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.namespace == "polarrwkv":
            self.counts[func._schema.name] += 1
        return func(*args, **(kwargs or {}))


def check(mode, surrogate):
    source = base.PolarSpikeQuantizer(mode, steps=4, surrogate=surrogate, norm="none", init_theta=1.)
    py = base.MatchedQuantizer(source, False, None).cuda()
    cu = MatchedCUDA(source, False, None).cuda()
    x = torch.arange(-6, 6, 0.125, device="cuda").reshape(1, 3, 32).requires_grad_()
    mask = torch.ones(1, 3, dtype=torch.bool, device="cuda")
    def run(q):
        c, e, _ = q(x, mask, all_valid=True)
        gc = torch.autograd.grad(c.sum(), (x,q.rho), retain_graph=True)
        ge = torch.autograd.grad(e.sum(), (x,q.rho))
        return c, e, *gc, *ge
    for i, (a,b) in enumerate(zip(run(py),run(cu),strict=True)):
        torch.testing.assert_close(a, b, atol=1e-5 if i>=2 else 0, rtol=1e-5 if i>=2 else 0)


if __name__ == "__main__":
    base.configure()
    v3 = backend()
    for mode in base.PAYLOADS:
        for surrogate in ("atan", "tri_unit", "tri_raw", "fast_sigmoid"):
            check(mode, surrogate)
    p = base.plan()
    _, model = base.load_run(p,base.GRAD,0)
    native = build(v3,p["configs"][base.GRAD],"v",0,model.state_dict())
    with CountOps() as trace:
        step(native, torch.randint(256,(2,2,256),device="cuda"))
    print(trace.counts)
    for op, n in (("polar_quant",58), ("wkv7",8), ("token_shift_1step",1)):
        for direction in ("forward","backward"):
            assert trace.counts[f"polarrwkv::{op}_{direction}"] >= n
