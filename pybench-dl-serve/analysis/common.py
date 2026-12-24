"""Shared result loading and scoring."""
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.registry import AXES, HIGHER  # noqa: E402
from harness.stats import geomean, median  # noqa: E402

BASE = "cp315"


def strata(values, mode):
    """Full mode alternates two input streams by process index; they do slightly
    different work, so pooling them would report input differences as noise."""
    return [values] if mode == "quick" or len(values) < 4 else [values[0::2], values[1::2]]


def center(ss):
    m = [median(s) for s in ss]
    return geomean(m) if min(m) > 0 else sum(m) / len(m)


def restate(res):
    """Replace pooled median/CV/CI by their stream-stratified versions (raw values untouched)."""
    rnd = random.Random(7)
    for b in res["benchmarks"].values():
        for v in b.get("metrics", {}).values():
            ss = strata(v["values"], res["mode"])
            v["median"] = center(ss)
            if len(v["values"]) < 2:
                v["ci95"], v["cv"] = [v["median"]] * 2, None
                continue
            dev = [(x / (sum(s) / len(s)) - 1) ** 2 for s in ss for x in s if sum(s)]
            dof = sum(len(s) - 1 for s in ss)
            v["cv"] = round(math.sqrt(sum(dev) / dof), 4) if dof else None
            bs = sorted(center([rnd.choices(s, k=len(s)) for s in ss]) for _ in range(500))
            v["ci95"] = [bs[12], bs[487]]


def load(paths):
    rs = {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        if "runtime" in d:
            rs[d["runtime"]["name"]] = d
    if not rs:
        raise SystemExit("no result files given")
    ints = {d["integrity_sha256"] for d in rs.values()}
    modes = {(d["mode"], d["seed"]) for d in rs.values()}
    if len(ints) > 1:
        raise SystemExit("refusing to compare: results come from different harness/workload versions: " + ", ".join(sorted(i[:12] for i in ints)))
    if len(modes) > 1:
        raise SystemExit(f"refusing to compare: different mode/seed: {modes}")
    for n, d in rs.items():
        if d.get("integrity_ok") is False:
            raise SystemExit(f"{n}: harness files changed during the run")
        restate(d)
    return rs


def is_higher(metric):
    return metric in HIGHER


def value(res, bench, metric):
    b = res["benchmarks"].get(bench)
    if not b or b["status"] != "OK" or metric not in b["metrics"]:
        return None
    return b["metrics"][metric]["median"]


def ratio(res, base, bench, metric):
    """>1 means better than the baseline, for every metric."""
    v, r = value(res, bench, metric), value(base, bench, metric)
    if v is None or r is None or not v or not r:
        return None
    return v / r if is_higher(metric) else r / v


def scored(base):
    return [(b["axis"], k, m) for k, b in base["benchmarks"].items() for m in b.get("scored", ())]


def axis_scores(res, base):
    """Geometric mean of per-benchmark means, so that a benchmark with three
    metrics does not outweigh one with a single metric.  None = did not finish."""
    out = {}
    for ax in AXES:
        per = {}
        for a, b, m in scored(base):
            if a == ax:
                per.setdefault(b, []).append(ratio(res, base, b, m))
        if not per:
            continue
        flat = [x for v in per.values() for x in v]
        out[ax] = None if None in flat else geomean([geomean(v) for v in per.values()])
    return out


def axis_ci(res, base, n=400):
    """Bootstrap 95% CI of each axis score, resampling processes of both runs within streams."""
    rnd = random.Random(11)
    cells = {}
    for ax, b, m in scored(base):
        x, y = (r["benchmarks"].get(b, {}).get("metrics", {}).get(m) for r in (res, base))
        cells.setdefault(ax, {}).setdefault(b, []).append((x and strata(x["values"], res["mode"]), y and strata(y["values"], base["mode"]), is_higher(m)))
    out = {}
    for ax, bs in cells.items():
        if any(x is None or y is None for v in bs.values() for x, y, _ in v):
            out[ax] = None
            continue
        s = []
        for _ in range(n):
            per = []
            for v in bs.values():
                r = []
                for x, y, hi in v:
                    p, q = (center([rnd.choices(k, k=len(k)) for k in z]) for z in (x, y))
                    r.append(p / q if hi else q / p)
                per.append(geomean(r))
            s.append(geomean(per))
        s.sort()
        out[ax] = [s[int(.025 * n)], s[int(.975 * n) - 1]]
    return out


DEFAULT_FLOOR = 0.08
QUICK_FLOOR = 0.15     # quick scores of CPython builds differ from full mode by up to about this much


def noise_floor(repeat_path, base):
    """Largest axis-score change between two runs of the *same* baseline binary.
    Within-run CIs miss drift between runs, so this is the smallest difference we call real.
    Returns (floor, per-axis A/A scores)."""
    if base["mode"] == "quick":
        return QUICK_FLOOR, None
    if not repeat_path or not Path(repeat_path).exists():
        return DEFAULT_FLOOR, None
    rep = load([repeat_path])[base["runtime"]["name"]]
    if (rep["mode"], rep["seed"], rep["integrity_sha256"]) != (base["mode"], base["seed"], base["integrity_sha256"]):
        return DEFAULT_FLOOR, None
    aa = axis_scores(rep, base)
    return math.exp(max(abs(math.log(v)) for v in aa.values())) - 1, aa


def detectable(score, ci, floor):
    """A score differs from the baseline if it clears the A/A floor and its CI excludes 1."""
    return score is None or (abs(math.log(score)) > math.log(1 + floor) and not ci[0] <= 1 <= ci[1])


def dominates(a, b, floor=DEFAULT_FLOOR):
    """a is not worse than b on any axis and better on at least one, where 'worse' and
    'better' must exceed the A/A noise floor; a DNF never dominates and loses to any finish."""
    if None in a.values():
        return False
    bv = {k: (v if v is not None else 0.0) for k, v in b.items()}
    return all(a[k] * (1 + floor) >= bv[k] for k in a) and any(a[k] > bv[k] * (1 + floor) for k in a)


def fmt(x, nd=2):
    return "DNF" if x is None else f"{x:.{nd}f}"
