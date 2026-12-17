"""Run in a fresh interpreter. Private FP32 v3 backend for matched L8 probes."""
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from Experiments.build_matched_v3 import DEST, ROOT, SRC, adapt
from Experiments import train_l8_matched_wkv as ref
from Experiments.train_l8_matched_wkv import base, need
from Benchmarks.IO import _atomic_write_json


def backend():
    import PolarRWKV
    need("PolarRWKV.v3" not in sys.modules, "Use a fresh process")
    cu = "csrc/quantizer_cuda.cu"
    need((DEST/cu).read_text(encoding="utf8") == adapt((SRC/cu).read_text(encoding="utf8")), "Rebuild private v3")
    PolarRWKV.__path__.insert(0, str(ROOT))
    try:
        from PolarRWKV import v3
    finally:
        PolarRWKV.__path__.pop(0)
    need(v3.ensure_native_ops(), str(v3.native_ops_error()))
    need(DEST / "_C.pyd" == Path(sys.modules["PolarRWKV.v3._C"].__file__), "Wrong extension")
    return v3


def native_forward(self, x, valid_mask, *, diagnostics=False, all_valid=False, invalid_mask=None):
    from PolarRWKV.v3 import _ops, PolarSpikeQuantizer
    if diagnostics or self.use_original_forward or not x.is_cuda:
        return base.MatchedQuantizer.forward(self, x, valid_mask, diagnostics=diagnostics,
                                             all_valid=all_valid, invalid_mask=invalid_mask)
    need(x.dtype == torch.float32 and not self.first_event and self.steps == 4, "FP32 matched only")
    th = self.theta
    cb = self.center_bias
    codes, events, _, _ = torch.ops.polarrwkv.polar_quant_forward(
        x, th, cb if cb is not None else x.new_empty(0),
        valid_mask if not all_valid else valid_mask.new_empty(0),
        {"signed": 6, "binary_sq": 7}[self.mode], 4, _ops.SURR_TO_ID[self.surrogate],
        float(self.surr_alpha), _ops.NORM_TO_ID[self.norm], PolarSpikeQuantizer._param_mode(self, x, th),
        cb is not None, not all_valid, False)
    return codes, events, None


class MatchedCUDA(base.MatchedQuantizer):
    forward = native_forward


ARMS = {"matched": (), "in": ("in",), "v": ("v",), "o": ("o",), "all": ("in", "v", "o")}


def build(v3, config, arm, seed, state):
    restore = {site + "_quant" for site in (ARMS[arm] if isinstance(arm, str) else arm)}
    if not v3:
        model = base.build_model(config, seed=seed, **base.SHAPE)
    else:
        kwargs = {k: v for k, v in config.items() if k not in ("name", "first_calibration", "first_event_targets")}
        model = v3.PolarRWKV7LM(**kwargs, seed=seed, **base.SHAPE)
    count = 0
    for name, q in list(model.named_modules()):
        key = name.split(".")[-1]
        if key not in base.SITES:
            continue
        if key in restore:
            if not v3:
                model.set_submodule(name, base.PolarSpikeQuantizer(q.mode, steps=4, param_shape=q.param_shape,
                    use_center_bias=q.center_bias is not None, surrogate=q.surrogate, surr_alpha=q.surr_alpha, norm=q.norm))
        else:
            if v3:
                model.set_submodule(name, MatchedCUDA(q, False, None))
            count += 1
    need(count == 42 - len(restore)*8, "Layout mismatch")
    model.load_state_dict(state, strict=True)
    return model.cuda()


def check_sites(py, cuda):
    checked = set()
    for name, q in py.named_modules():
        if not isinstance(q, base.PolarSpikeQuantizer):
            continue
        key = name.split(".")[-1]
        if key in checked:
            continue
        checked.add(key)
        other = cuda.get_submodule(name)
        shape = (4, 16, 4, 64) if key in ("r_quant", "k_quant", "v_quant") else (4, 16, 512 if key=="ffn_mid_quant" else 256)
        x = torch.randn(shape, device="cuda", requires_grad=True)
        mask = torch.rand(shape[:2], device="cuda") > 0.2
        weights = (torch.randn_like(x), torch.randn_like(x))
        def compute(m):
            c, e, _ = m(x, mask)
            grad = torch.autograd.grad((c, e), (x, *m.parameters()), weights)
            return c, e, *grad
        for i, (a,b) in enumerate(zip(compute(q), compute(other), strict=True)):
            torch.testing.assert_close(a,b,atol=0 if i<2 else 0.001, rtol=0 if i<2 else 0.0001,
                                       msg=lambda msg: f"{key} output {i}: {msg}")
    return sorted(checked)


def step(model, batch, opt=None):
    model.zero_grad(set_to_none=True)
    outs = []
    for x,y in zip(*(t.split(16) for t in batch)):
        logits, rate = model(x, torch.ones_like(x,dtype=torch.bool), all_valid=True)
        loss = (F.cross_entropy(logits.flatten(0,1), y.flatten()) + 0.5 * rate) / 2
        loss.backward()
        outs.append((logits.detach(), rate.detach(), loss.detach()))
    if opt is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        return
    grad = torch.cat([p.grad.flatten() for _,p in sorted(model.named_parameters()) if p.grad is not None])
    return torch.cat([o[0] for o in outs]), sum(o[1] for o in outs)/2, sum(o[2] for o in outs), grad


def timing(model, batch):
    opt = base.trainer.make_rwkv_optimizer(model, lr=0.00005, weight_decay=0.05)
    times = []
    for i in range(13):
        torch.cuda.synchronize()
        start = time.perf_counter()
        step(model,batch,opt)
        torch.cuda.synchronize()
        if i>=3:
            times.append(time.perf_counter()-start)
    return statistics.median(times)


def main():
    base.configure()
    v3 = backend()
    p = base.plan()
    cfg = p["configs"][base.GRAD]
    info, model = base.load_run(p, base.GRAD, 0)
    streams = base.trainer.load_gutenberg_streams(load_test=False)
    docs = streams["train"]
    weights = torch.tensor([max(1,len(s)-257) for _,s in docs],dtype=torch.float32)
    batch = tuple(t.cuda() for t in base.trainer.sample_random_batch(docs, weights, 32, 256,
                  torch.Generator().manual_seed(202603)))
    results = dict(checkpoint=info["checkpoint"], extension=ref.sha(DEST/"_C.pyd"), gpu=torch.cuda.get_device_name())
    for arm in ARMS:
        py, cuda = [build(b,cfg,arm,0,model.state_dict()) for b in (None,v3)]
        torch.manual_seed(37)
        row = dict(sites=check_sites(py,cuda))
        a,r,l,g = step(py,batch)
        b,s,m,h = step(cuda,batch)
        row.update(top1_disagree=(a.argmax(-1)!=b.argmax(-1)).float().mean().item(),
                   loss_diff=(m-l).item(), rate_diff=(s-r).item(),
                   grad_cos=F.cosine_similarity(g,h,dim=0).item(), grad_rel=((g-h).norm()/g.norm()).item())
        if arm=="v":
            row.update(py_seconds=timing(py,batch),cuda_seconds=timing(cuda,batch))
        print(arm,row,flush=True)
        results[arm] = row
        del py,cuda
    _atomic_write_json(ROOT/"probe.json",results)


@torch.no_grad()
def frozen():
    base.configure()
    v3 = backend()
    p, full = base.plan(), ref.plan()
    streams = base.trainer.load_gutenberg_streams(load_test=False)
    x, y = base.trainer.build_non_overlapping_blocks(streams["internal_val"], 256)
    need(len(x) == 4552, "Unexpected coverage")
    idx = torch.linspace(0, len(x)-1, 128, dtype=torch.long)
    rows = []
    for seed in base.SEEDS:
        for endpoint in ("matched", "all"):
            info, model = (base.load_run(p, base.GRAD, seed) if endpoint == "matched"
                           else ref.load_run(full, seed))
            for site in ("control", "in", "v", "o"):
                sites = set(ARMS[endpoint])
                if site != "control":
                    sites.symmetric_difference_update([site])
                def score(engine, a, b):
                    m = build(engine, p["configs"][base.GRAD], sites, seed, model.state_dict())
                    return base.trainer.evaluate_blocks(m, a, b, torch.device("cuda"), batch_size=32)
                row = dict(seed=seed, endpoint=endpoint, switch=site, restored=sorted(sites),
                           checkpoint=info["checkpoint"], cuda=score(v3, x, y))
                if seed == 0:
                    row.update(sample_cuda=score(v3, x[idx], y[idx]), sample_py=score(None, x[idx], y[idx]))
                rows.append(row)
                print(seed,endpoint,site,row["cuda"]["acc"],row["cuda"]["nll"],flush=True)
    _atomic_write_json(ROOT/"frozen.json",dict(rows=rows,extension=ref.sha(DEST/"_C.pyd")))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", action="store_true")
    frozen() if parser.parse_args().frozen else main()
