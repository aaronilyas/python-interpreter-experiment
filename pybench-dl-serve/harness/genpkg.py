"""Generate the synthetic import graph for `cold_import` from a seed.

Shape modelled on importing an ML stack: a few hundred modules in nested
subpackages, decorators and metaclasses doing work at import time, heavy typing
use, a stdlib fan-out, and a digest that depends on really executing modules.
"""
import random
from pathlib import Path

STDLIB = ["json", "logging", "argparse", "inspect", "asyncio", "collections", "functools", "contextlib", "tempfile", "pathlib",
          "concurrent.futures", "multiprocessing", "decimal", "fractions", "uuid", "http.client", "email.message", "socket",
          "threading", "queue", "textwrap", "string", "random", "statistics", "hashlib", "importlib.metadata", "unittest.mock", "csv"]
BASE = '''
from __future__ import annotations
import abc, enum, functools, typing
REGISTRY: typing.Dict[str, type] = {}
def register(name):
    def deco(cls):
        REGISTRY[name] = cls
        return cls
    return deco
class AutoMeta(abc.ABCMeta):
    """Collects annotated fields like an ORM/config metaclass."""
    def __new__(m, name, bases, ns, **kw):
        cls = super().__new__(m, name, bases, ns)
        cls._fields = tuple(sorted({k for b in cls.__mro__ for k in getattr(b, "FIELDS", ())}))
        return cls
class ModuleBase(metaclass=AutoMeta):
    FIELDS = ("training",)
    @abc.abstractmethod
    def forward(self, x): ...
def fold(*vals):
    h = 17
    for v in vals:
        for ch in str(v):
            h = (h * 31 + ord(ch)) & 0x7FFFFFFF
    return h
'''


def generate(dst, pkg, seed, n):
    rnd = random.Random(seed)
    root = Path(dst) / pkg
    groups = ["nn", "ops", "models", "serving", "utils"]
    for g in groups:
        (root / g).mkdir(parents=True, exist_ok=True)
    (root / "_base.py").write_text(BASE)
    names, members = [], {g: [] for g in groups}
    for i in range(n):
        g = groups[i % len(groups)]
        mod = f"mod_{i:03d}"
        deps = rnd.sample(names, min(len(names), rnd.randint(0, 3)))
        L = ['"""Generated module %d."""' % i, "from __future__ import annotations", "import dataclasses, enum, functools, typing",
             f"import {rnd.choice(STDLIB)}", f"import {rnd.choice(STDLIB)}",
             f"from {pkg}._base import ModuleBase, fold, register"]
        L += [f"from {pkg}.{dg}.{dm} import Config as Dep{k}, SCALE as S{k}" for k, (dg, dm) in enumerate(deps)]
        L += [f"SCALE = {rnd.randint(2, 99)}" + "".join(f" + S{k}" for k in range(len(deps))), 'T = typing.TypeVar("T")',
              "class Kind(enum.Enum):"] + [f"    K{j} = {rnd.randint(1, 10**6)}{j}" for j in range(4)]
        L += ["@dataclasses.dataclass(%s)" % rnd.choice(["", "frozen=True", "order=True", "slots=True"]), "class Config:"]
        nf = rnd.randint(4, 9)
        for j in range(nf):
            t, v = rnd.choice([("int", rnd.randint(0, 999)), ("float", rnd.randint(0, 99) / 8), ("str", repr("v%d" % rnd.randint(0, 999))),
                               ("typing.Optional[int]", None), ("typing.Tuple[int, ...]", "(1, %d)" % rnd.randint(1, 9)),
                               ("typing.Callable[[int], str]", "str")])
            L.append(f"    f{j}: {t} = {v}")
        L.append("    def size(self) -> int:\n        return sum(1 for f in dataclasses.fields(self) if getattr(self, f.name) is not None)")
        for j in range(rnd.randint(1, 3)):
            L += [f'@register("{mod}.{j}")', f"class Layer{j}(ModuleBase, typing.Generic[T]):",
                  f'    FIELDS = ("w{j}", "b{rnd.randint(0, 5)}")',
                  "    def __init__(self, cfg: Config, *, bias: bool = True) -> None:\n        self.cfg, self.bias = cfg, bias",
                  "    def forward(self, x: typing.Union[int, float]) -> float:",
                  f"        y = x * {rnd.randint(2, 9)} + {rnd.randint(0, 9)}",
                  f"        return float(y) if self.bias else y / {rnd.randint(2, 9)}",
                  "    @functools.lru_cache(maxsize=None)\n    def plan(self, n: int) -> typing.List[int]:",
                  f"        return [i for i in range(n) if i % {rnd.randint(2, 7)}]"]
        L += [f"TABLE = {{'{rnd.randint(0, 999)}_%d' % i: i * {rnd.randint(2, 50)} for i in range({rnd.randint(16, 64)})}}",
              "def fingerprint() -> int:",
              "    c = Config()",
              "    return fold(SCALE, c.size(), sum(TABLE.values()), Layer0._fields, Layer0(c).forward(3), [k.value for k in Kind])"]
        (root / g / f"{mod}.py").write_text("\n".join(L) + "\n")
        names.append((g, mod)); members[g].append(mod)
    for g in groups:
        (root / g / "__init__.py").write_text(f'"""{g}: {len(members[g])} modules."""\n')
    (root / "__init__.py").write_text("\n".join(f"from {pkg}.{g} import {m}" for g, m in names) + "\n")
    return [m for _, m in rnd.sample(names, n * 2 // 5)]
