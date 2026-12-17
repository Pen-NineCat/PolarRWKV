"""Same GPU, fixed batch and weights. Isolate three native operator families in FP32."""
from collections import Counter
from contextlib import ExitStack
from itertools import product
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from Diagnostics import diag_l8_matched_v3 as probe
from Experiments.train_l8_cuda_sites import OUT, base, need, save, trainer


class Trace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.dtypes = Counter()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func.namespace == "polarrwkv":
            self.ops[func._schema.name] += 1
        for t in tree_leaves((args, result)):
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                self.dtypes[str(t.dtype)] += 1
        return result


def compare(ref, run):
    a, r, l, g = ref
    b, s, m, h = run
    return dict(changed=int((a.argmax(-1)!=b.argmax(-1)).sum()),
                max_logit=float((a-b).abs().max()), rate_delta=float(s-r), loss_delta=float(m-l),
                grad_rel=float((g-h).norm()/g.norm()),
                grad_cos=float(torch.nn.functional.cosine_similarity(g,h,dim=0)))


def main():
    base.configure()
    v3 = probe.backend()
    from PolarRWKV.v3 import wkv7, quantizer
    p = base.plan()
    info, old = base.load_run(p, base.GRAD, 0)
    docs = trainer.load_gutenberg_streams(load_test=False)["train"]
    weights = torch.tensor([max(1,len(s)-257) for _,s in docs],dtype=torch.float32)
    batch = tuple(t.cuda() for t in trainer.sample_random_batch(docs, weights, 32, 256,
                  torch.Generator().manual_seed(202603)))
    report = dict(checkpoint=info["checkpoint"], gpu=torch.cuda.get_device_name(),
                  tf32=torch.backends.cuda.matmul.allow_tf32, autocast=torch.is_autocast_enabled("cuda"),
                  targets=batch[0].numel(), arms={})
    for arm in probe.ARMS:
        py, cu = [probe.build(v,p["configs"][base.GRAD],arm,0,old.state_dict()) for v in (None,v3)]
        codes = {}
        def record(name):
            def hook(q, inputs, output):
                codes.setdefault(name, []).append(output[0].detach().to("cpu",torch.int8))
            return hook
        for name,q in py.named_modules():
            if isinstance(q,base.PolarSpikeQuantizer):
                q.register_forward_hook(record(name))
        ref = probe.step(py,batch)
        need(len(codes)==58,"Missing reference sites")
        rows = {}
        for quant,wkv,shift in product((False,True),repeat=3):
            key = "".join(k for k,v in zip("QWS",(quant,wkv,shift)) if v) or "fallback"
            with ExitStack() as stack:
                if not wkv:
                    stack.enter_context(patch.object(wkv7,"can_use_native_wkv7",lambda x:False))
                if not shift:
                    stack.enter_context(patch.object(wkv7,"can_use_native_shift",lambda x:False))
                if not quant:
                    stack.enter_context(patch.object(quantizer,"can_use_native_quant",lambda x:False))
                    stack.enter_context(patch.object(probe.MatchedCUDA,"forward",base.MatchedQuantizer.forward))
                if key=="QWS" and arm=="matched":
                    trace = stack.enter_context(Trace())
                run = probe.step(cu,batch)
            rows[key] = compare(ref,run)
            del run
        if arm=="matched":
            report.update(ops=dict(trace.ops),dtypes=dict(trace.dtypes))
        diffs = {}
        visits = Counter()
        def clamp(name):
            def hook(q, inputs, output):
                c,e,stats = output
                gold = codes[name][visits[name]].to(c.device,c.dtype)
                visits[name] += 1
                diffs[name] = diffs.get(name,0)+int((c!=gold).sum())
                # Force both outputs but keep the native local backward.
                ev = gold.abs()/4
                if isinstance(q,probe.MatchedCUDA):
                    ev = (gold.abs()>0).float()/4
                    for level in ((2,4,8) if q.mode=="signed" else (4,8,16)):
                        ev += (gold.abs()>=level).float()/4
                return gold+(c-c.detach()), ev+(e-e.detach()),stats
            return hook
        for name,q in cu.named_modules():
            if name in codes:
                q.register_forward_hook(clamp(name))
        rows["forced"] = compare(ref,probe.step(cu,batch))
        need(len(visits)==58 and set(visits.values())=={2},"Unexpected ordering")
        report["arms"][arm] = dict(rows=rows,local_changes={k:v for k,v in diffs.items() if v})
        print(arm,{k:d["changed"] for k,d in rows.items()},rows["forced"]["grad_rel"],
              report["arms"][arm]["local_changes"],flush=True)
        del cu,py,ref
    print(report["ops"],report["dtypes"])
    save(OUT/"precision.json",report)


if __name__=="__main__":
    main()
