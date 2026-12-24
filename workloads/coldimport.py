"""Axis 6a - process boot plus import of a large generated package.

The package (harness/genpkg.py) has hundreds of modules full of dataclasses,
annotations, enums, ABCs, metaclasses and registries.  The digest needs values
from a seed-chosen subset, so those modules must really be executed."""
import importlib

from pbcommon import M31, digest_ints


def setup(cfg):
    pkg = importlib.import_module(cfg["pkg"])
    ck = 1
    for name in cfg["touch"]:
        ck = (ck * 31 + getattr(pkg, name).fingerprint()) & M31
    if cfg.get("ext"):
        pb = importlib.import_module(cfg["ext"])
        ck = (ck + pb.Tensor((2, 2), seed=ck).fp) & M31

    def step(c):
        return digest_ints(ck, int.from_bytes(c[:4], "little"))

    return step
