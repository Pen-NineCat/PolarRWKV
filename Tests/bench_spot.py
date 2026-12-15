"""Microbenchmark the quantizer forward and both surrogate gradients, without training."""

from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter

import torch

from PolarRWKV.v1.quantizer import PolarSpikeQuantizer


def benchmark(device: torch.device, *, iterations: int = 50, repeats: int = 5):
    torch.manual_seed(0)
    mask = torch.ones(64, 64, device=device, dtype=torch.bool)
    cases = [("signed", 4, 128), ("spot", 3, 128), ("spot", 4, 128),
             ("binary_sq", 4, 256), ("pot", 5, 256)]
    inputs = {d: torch.randn(64, 64, d, device=device, requires_grad=True) for d in (128, 256)}
    for mode, steps, width in cases:
        q = PolarSpikeQuantizer(mode, steps=steps, surrogate="mode_matched").to(device)
        x = inputs[width]
        q.fit_values([(x, mask)])
        gradients = (torch.ones_like(x), torch.full_like(x, 0.25))

        def step():
            codes, events, _ = q(x, mask, all_valid=True)
            return torch.autograd.grad((codes, events), (x, q.rho), grad_outputs=gradients)

        for _ in range(10):
            dx, drho = step()
        if not (torch.isfinite(dx).all() and torch.isfinite(drho).all()):
            raise ValueError(f"Nonfinite gradients for {mode}")
        samples = []
        for _ in range(repeats):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            for _ in range(iterations):
                step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            samples.append(1000 * (perf_counter() - start) / iterations)
        print(f"{mode:10} steps={steps} width={width} median={median(samples):.4f} ms "
              f"({min(samples):.4f}-{max(samples):.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    benchmark(torch.device(args.device))
