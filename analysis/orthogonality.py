#!/usr/bin/env python3
"""Orthogonality audit: pairwise Spearman rank correlation of benchmarks (and
axes) across runtimes.

    python analysis/orthogonality.py results/full/*.json --json results/orthogonality.json

Two views are printed because CPython variants are near-duplicates of each
other: `all` uses every configuration, `engines` one configuration per engine.
"""
import argparse
import itertools
import json
import math
import random
from pathlib import Path

from common import AXES, BASE, axis_scores, geomean, load, noise_floor, ratio, scored
from harness.stats import spearman

ENGINES = ["cp314", "cp315", "cp315t", "pypy", "graalpy"]
THRESH = 0.85
# One-switch experiments: (what changed, configuration with it, configuration without it)
SWITCHES = [("lazy imports", "cp315-lazy", "cp315"), ("JIT (CPython)", "cp315-jit", "cp315"), ("mimalloc", "cp315-mimalloc", "cp315"),
            ("cycle GC off", "cp315-nogc", "cp315"), ("free-threaded build", "cp315t-gil", "cp315"), ("GIL removed", "cp315t", "cp315t-gil"),
            ("JIT (PyPy)", "pypy", "pypy-nojit")]


def null_rate(n):
    """Share of random orderings of n runtimes with |r| > THRESH (exact for n <= 8, else 20,000 shuffles)."""
    x = list(range(n))
    if n <= 8:
        ps = itertools.permutations(x)
    else:
        r = random.Random(3)
        ps = (r.sample(x, n) for _ in range(20000))
    k = [abs(spearman(x, list(p))) > THRESH for p in ps]
    return sum(k) / len(k)


def separation(vec, a, b, floor):
    """The one-switch experiment that best tells a and b apart, and how clearly:
    "one moves"   one of them moves beyond the noise floor, the other does not or moves the other way
    "size only"   both move the same way, by amounts that differ beyond the noise floor
    "none"        no switch tells them apart"""
    t, best = math.log(1 + floor), None
    for name, on, off in SWITCHES:
        v = [vec[k].get(c) for k in (a, b) for c in (on, off)]
        if not all(v):
            continue
        x, y = math.log(v[0] / v[1]), math.log(v[2] / v[3])
        clear = abs(x - y) > t
        kind = "none" if not clear else "size only" if min(abs(x), abs(y)) > t and x * y > 0 else "one moves"
        key = (("none", "size only", "one moves").index(kind), abs(x - y))
        if best is None or key > best[0]:
            best = (key, {"kind": kind, "switch": name, "effect_a": math.exp(x), "effect_b": math.exp(y)})
    return best and best[1]


def matrix(vec, names):
    ks = list(vec)
    m = {}
    for i, a in enumerate(ks):
        for b in ks[i:]:
            x = [(vec[a][n], vec[b][n]) for n in names if vec[a].get(n) is not None and vec[b].get(n) is not None]
            m[a, b] = m[b, a] = (spearman([p[0] for p in x], [p[1] for p in x]) if len(x) >= 4 else float("nan"), len(x))
    return m


def boot(vec, a, b, names, n=2000):
    r = random.Random(1)
    x = [(vec[a][k], vec[b][k]) for k in names if vec[a].get(k) is not None and vec[b].get(k) is not None]
    s = []
    for _ in range(n):
        y = r.choices(x, k=len(x))
        v = spearman([p[0] for p in y], [p[1] for p in y])
        if not math.isnan(v):
            s.append(v)
    s.sort()
    return [round(s[int(.025 * len(s))], 2), round(s[int(.975 * len(s)) - 1], 2)] if s else [None, None]


def show(title, m, ks):
    print(f"\n{title}")
    lab = [chr(65 + i) if i < 26 else "a" + chr(65 + i - 26) for i in range(len(ks))]
    print(" " * 28 + " ".join(f"{l:>5s}" for l in lab))
    for i, a in enumerate(ks):
        print(f"{lab[i]:>2s} {a[:24]:24s} " + " ".join(f"{m[a, b][0]:5.2f}" for b in ks[:i + 1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--repeat", default=str(Path(__file__).resolve().parent.parent / "results/repeat/cp315.json"))
    ap.add_argument("--json")
    a = ap.parse_args()
    rs = load(a.runs)
    base = rs[BASE]
    names = list(rs)
    eng = [n for n in ENGINES if n in rs]
    # benchmark vector = geomean of its scored-metric ratios; a DNF ranks last
    per = {}
    for ax, b, m in scored(base):
        per.setdefault(b, []).append(m)
    vec, axis_of = {}, {}
    for b, ms in per.items():
        axis_of[b] = base["benchmarks"][b]["axis"]
        vec[b] = {}
        for n in names:
            st = rs[n]["benchmarks"].get(b, {}).get("status")
            r = [ratio(rs[n], base, b, m) for m in ms]
            vec[b][n] = geomean(r) if None not in r else (0.0 if st == "FAILED" else None)
    axv = {ax: {} for ax in AXES}
    for n in names:
        for k, v in axis_scores(rs[n], base).items():
            axv[k][n] = v if v is not None else 0.0
    # benchmark-level A/A change: a switch must separate two benchmarks by more than this
    rep = load([a.repeat])[BASE] if noise_floor(a.repeat, base)[1] else None
    aa = {b: geomean([ratio(rep, base, b, m) for m in ms]) for b, ms in per.items()} if rep else {}
    bfloor = math.exp(max(abs(math.log(v)) for v in aa.values())) - 1 if aa else 0.2
    print(f"benchmark-level A/A floor: {bfloor:.1%}")
    out = {"threshold": THRESH, "benchmark_noise_floor": bfloor, "benchmark_aa": aa, "runtimes": names, "engines": eng, "views": {}, "benchmark_ratios": vec, "axis_ratios": axv}
    for label, ns in (("all", names), ("engines", eng)):
        mb, ma = matrix(vec, ns), matrix(axv, ns)
        show(f"[{label}: n={len(ns)}] benchmarks, Spearman r", mb, list(vec))
        show(f"[{label}: n={len(ns)}] axes, Spearman r", ma, list(axv))
        ks = list(vec)
        hi = [{"a": x, "b": y, "r": round(mb[x, y][0], 3), "ci95": boot(vec, x, y, ns), "n": mb[x, y][1], "same_axis": axis_of[x] == axis_of[y], "separation": separation(vec, x, y, bfloor)}
              for i, x in enumerate(ks) for y in ks[i + 1:] if abs(mb[x, y][0]) > THRESH]
        ak = list(axv)
        hia = [{"a": x, "b": y, "r": round(ma[x, y][0], 3), "ci95": boot(axv, x, y, ns), "separation": separation(axv, x, y, bfloor)} for i, x in enumerate(ak) for y in ak[i + 1:] if abs(ma[x, y][0]) > THRESH]
        print(f"\npairs with |r| > {THRESH}: benchmarks {len(hi)} of {len(ks) * (len(ks) - 1) // 2}, axes {len(hia)} of {len(ak) * (len(ak) - 1) // 2}")
        def sep(h):
            q = h["separation"]
            return f"   [{q['kind']}] {q['switch']}: {q['effect_a']:.2f}x vs {q['effect_b']:.2f}x" if q else ""
        for h in sorted(hi, key=lambda h: (h["same_axis"], -abs(h["r"]))):
            print(f"  {h['r']:+.2f} {h['ci95']}  {h['a']} ~ {h['b']}" + ("   (same axis)" if h["same_axis"] else "") + sep(h))
        for h in hia:
            print(f"  AXIS {h['r']:+.2f} {h['ci95']}  {h['a']} ~ {h['b']}" + sep(h))
        nr = null_rate(len(ns))
        print(f"expected by chance for unrelated rankings: {nr:.1%} of pairs = {nr * len(ks) * (len(ks) - 1) / 2:.1f} benchmark pairs, {nr * len(ak) * (len(ak) - 1) / 2:.1f} axis pairs")
        off = [mb[x, y][0] for i, x in enumerate(ks) for y in ks[i + 1:] if axis_of[x] != axis_of[y] and not math.isnan(mb[x, y][0])]
        out["views"][label] = {"n": len(ns), "benchmarks": {x: {y: round(mb[x, y][0], 3) for y in ks} for x in ks}, "axes": {x: {y: round(ma[x, y][0], 3) for y in ak} for x in ak},
                               "high_pairs": hi, "high_axis_pairs": hia, "null_rate": nr, "mean_abs_cross_axis_r": sum(map(abs, off)) / len(off)}
        print(f"mean |r| across axes: {out['views'][label]['mean_abs_cross_axis_r']:.2f}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1).replace("NaN", "null"))


if __name__ == "__main__":
    main()
