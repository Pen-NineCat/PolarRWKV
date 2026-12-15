"""Record the installed PRTS implementation and repository-local experiment sources."""

import hashlib
from pathlib import Path

from PolarRWKV.v1 import model, quantizer, wkv7

from .Paths import REPO_ROOT


def source_hashes(*files: str) -> dict[str, str]:
    paths = {m.__name__.replace(".", "/") + ".py": Path(m.__file__) for m in (model, quantizer, wkv7)}
    paths.update({name: REPO_ROOT / name for name in files})
    return {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}


L0_FILES = ("Experiments/train_lm.py", "Experiments/train_spot_l0.py", "Diagnostics/diag_spot_gap.py")
