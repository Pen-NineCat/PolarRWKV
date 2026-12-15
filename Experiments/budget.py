"""Shared PRTS v2 wiring and provenance for K4_budget transfer runs."""

import hashlib
import json
from importlib.metadata import distribution
from pathlib import Path

from Benchmarks.IO import _atomic_write_json
from Benchmarks.Sources import source_hashes


def budget_arm(overrides=None) -> dict:
    from PolarRWKV.v2 import rwkv7_config

    return {"name": "spot:K4_budget", **rwkv7_config("K4_budget", site_rate_targets=overrides)}


def build_lm(cfg, **shape):
    if "site_rate_targets" in cfg:
        from PolarRWKV.v2 import PolarRWKV7LM
    else:
        from PolarRWKV.v1 import PolarRWKV7LM
    return PolarRWKV7LM(**{key: value for key, value in cfg.items() if key != "name"}, **shape)


def budget_protocol(args, arms, hashes):
    """Require a fresh output directory when configuration or source changes."""
    from PolarRWKV.v2 import model

    hashes.update(source_hashes("Experiments/budget.py", "pyproject.toml", "uv.lock"))
    hashes["PolarRWKV/v2/model.py"] = hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest()
    info = json.loads(distribution("prts").read_text("direct_url.json"))
    settings = {k: v for k, v in vars(args).items() if k not in ("output_dir", "site_rate_targets")}
    protocol = json.loads(json.dumps(dict(args=settings, arms=arms, sources=hashes,
                                          prts=info["vcs_info"]["commit_id"]), default=str))
    path = args.output_dir / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != protocol:
            raise ValueError(f"Changed budget protocol, use a new output directory: {path.parent}")
    elif path.parent.exists() and any(path.parent.iterdir()):
        raise ValueError(f"Missing protocol in nonempty directory: {path.parent}")
    else:
        _atomic_write_json(path, protocol)
    return protocol
