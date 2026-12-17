"""Frozen four-arm comparison on the six books used for WKV_T4."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from Benchmarks.IO import _atomic_write_json
from Diagnostics import diag_l8_wkv_t4 as wkv
from Experiments import train_l8_payload_mechanisms as training
from Experiments.train_long_pairs import LOCAL, need, read, sha

NAME = "rwkv7-l8-matched-books-s012-v1"
OUT = LOCAL / NAME
ARCHIVES = training.ARCHIVES
REFERENCES = {
    wkv.NAME: "13b265bd0d613e8528603b7de1226a0aea28cc74f5f1701aa49f08e172653d21",
    training.NAME: "fb2e16694598611e53f084c07353d6833fca620087705040b808aaacbf63dd68",
}
ARM = training.GRAD
SEEDS = training.SEEDS


def score():
    training.configure()
    OUT.mkdir(parents=True, exist_ok=True)
    docs, metadata = wkv.books()
    for name, digest in REFERENCES.items():
        need(sha(ARCHIVES / (name + ".zip")) == digest, "Unexpected archive: " + name)
    p = training.plan()
    with ZipFile(ARCHIVES / (wkv.NAME + ".zip")) as z:
        prefix = "Results/" + wkv.NAME + "/"
        need(json.loads(z.read(prefix + "protocol.json"))["books"] == metadata, "Book mismatch")
        need(z.read(prefix + "source/Diagnostics/diag_l8_wkv_t4.py") == Path(wkv.__file__).read_bytes(),
             "Scoring source mismatch")
        old = json.loads(z.read(prefix + "analysis/paired.json"))
        for seed in SEEDS:
            for arm in wkv.ARMS:
                name = f"seed{seed}_{arm}.json"
                ref = json.loads(z.read(prefix + "analysis/" + name))
                _atomic_write_json(OUT / name, ref)
    with ZipFile(ARCHIVES / (training.NAME + ".zip")) as z:
        prefix = "Results/" + training.NAME + "/"
        need(p == json.loads(z.read(prefix + "protocol.json")) == read(training.OUT / "protocol.json"),
             "Training protocol changed")
        summary = json.loads(z.read(prefix + "analysis/paired.json"))
        protocol = dict(books=metadata, archives=REFERENCES, scorer=sha(Path(__file__)),
                        primary="256 Top-1, books weighted equally, payload_matched minus T4",
                        secondary="within-word, other, Top-5, NLL, micro averages, K4_budget and WKV_T4")
        path = OUT / "protocol.json"
        if not path.exists():
            _atomic_write_json(path, protocol)
        need(read(path) == protocol, "Scoring protocol changed")
        for seed in SEEDS:
            info, model = training.load_run(p, ARM, seed)
            key = prefix + f"seed{seed}/{ARM}/best.pt"
            need(hashlib.sha256(z.read(key)).hexdigest() == info["checkpoint"], "Different weights")
            path = OUT / f"seed{seed}_{ARM}.json"
            identity = dict(protocol=sha(OUT / "protocol.json"), checkpoint=info["checkpoint"])
            if path.exists():
                need(read(path)["identity"] == identity, "Stale scoring cache")
                continue
            model.cuda().eval()
            rows = {}
            for book in docs:
                rows[book[0]] = wkv.book_metrics(model, book, "cuda")
                print("Scored", seed, book[0], flush=True)
            _atomic_write_json(path, dict(identity=identity, books=rows,
                              shift_add_per_syn=summary["rows"][str(seed)][ARM]["shift_add_per_syn"]))
            del model
    return old

if __name__ == "__main__":
    score()
