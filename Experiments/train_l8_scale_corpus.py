"""Complete the 2 x 2 x 3 CUDA screen with 12 paired L8 runs."""
import ctypes
import json
import os
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from Experiments import train_l12_diverse as big
from Experiments.train_l12_diverse import (
    ARMS,H,K,SEEDS,REPO_ROOT,base,control,diag,need,old,probe,read,ref,save,sha,
)

NAME = "rwkv7-l8-l12-scale-corpus-s012-v1"
OUT = old.LOCAL/NAME
PRED = REPO_ROOT/"Docs/Results/L8_L12_规模语料交互_训练前预测.md"
LARGE = base.ARCHIVES/(big.NAME+".zip")
DIGEST = "72f1fd665f3f7309e45076690e1daf275619b350bd20ed3923ce585b5ed4a16d"
VERSIONS = ("original","expanded")
T = "T4"
ANCHOR = ("raw","initial","calibration_batch","params","layout")
SMALL_NAMES = {K:K,H:"OV_T4"}


def prepare():
    need(sha(LARGE)==DIGEST,"Changed expanded L12 reference")
    large,orig,data,schedules = big.prepare()
    with ZipFile(LARGE) as z,ZipFile(control.CUBE) as cube:
        need(json.loads(z.read("protocol.json"))==large,"Different data, sources or trajectories")
        prior = json.loads(cube.read("protocol.json"))
        need(prior==ref.plan("k4",16),"Different L8 implementation")
        anchors = {}
        for s in SEEDS:
            anchors[str(s)] = {}
            for a,name in SMALL_NAMES.items():
                info = json.loads(cube.read(f"seed{s}/{name}/run.json"))
                need([h["rng"] for h in info["history"]]==large["traces"]["original"][str(s)]["rng"]
                     and prior["configs"][name]==large["configs"][a]
                     and prior["restore"][name]==large["restore"][a],"Mismatched L8 control")
                anchors[str(s)][a] = {k:info[k] for k in (*ANCHOR,"checkpoint","best_step")}
    order = list(ARMS)
    queue = []
    for s in SEEDS:
        queue.append(["original",s,T])
        queue.extend(["expanded",s,a] for a in order[s:]+order[:s])
    p = dict(name=NAME,stage="scale_corpus",queue=queue,original=large["original"],
             shape=prior["shape"],args=prior["args"],micro=16,books=large["books"],
             restore=large["restore"],configs=large["configs"],sources=large["sources"],
             corpus=large["corpus"],traces=large["traces"],gpu=large["gpu"],cuda=large["cuda"],
             inputs={**large["inputs"],LARGE.name:DIGEST},anchors=anchors,
             predictions=sha(PRED),source=sha(Path(__file__)))
    return p,orig,data,schedules


def config(p,v):
    return dict(p,reference_batches=p["traces"][v])


def main():
    base.configure()
    v3 = probe.backend()
    p,orig,data,schedules = prepare()
    raw_weights = big.weights(orig)
    for v in VERSIONS:
        path = OUT/v/"protocol.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        expected = config(p,v)
        if not path.exists():
            save(path,expected)
        need(read(path)==expected,"Protocol changed")
    print("Paired protocol verified",flush=True)
    records = {}
    initial = ref.initial
    def original_calibration(cfg,s,a,_docs,_weights):
        state,meta = initial(cfg,s,a,orig,raw_weights)
        if a in SMALL_NAMES:
            anchor = p["anchors"][str(s)][a]
        else:
            anchor = records.get(("original",s,T),meta)
        need(all(meta[k]==anchor[k] for k in meta),"Unpaired calibrated weights")
        return state,meta
    with patch.object(ref,"initial",original_calibration):
        for v,s,a in p["queue"]:
            folder = OUT/v
            cfg = config(p,v)
            if not (folder/f"seed{s}"/a/"run.json").exists():
                batches = (orig,raw_weights,data[2]) if v=="original" else data
                print("Corpus",v,s,a,flush=True)
                ref.train(big.view(cfg,a),v3,s,a,batches,folder)
            r = ref.verified(cfg,folder,s,a)
            records[v,s,a] = r
            anchor = records["original",s,T] if a==T else p["anchors"][str(s)][a]
            need(all(r[k]==anchor[k] for k in ANCHOR) and r["params"]==4628645
                 and r["raw"]==p["anchors"][str(s)][K]["raw"],"Unpaired model")
            print("Verified",v,s,a,r["best_step"],flush=True)
    from Diagnostics.diag_l8_scale_corpus import analyze
    analyze(p,v3,records,orig,data[0],schedules)


if __name__=="__main__":
    if os.name=="nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
