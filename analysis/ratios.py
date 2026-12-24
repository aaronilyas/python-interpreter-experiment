#!/usr/bin/env python3
"""Print every scored metric as a ratio vs the baseline (>1 better): `ratios.py results/full/*.json`."""
import sys

from common import BASE, load, ratio, scored

rs = load(sys.argv[1:])
names = [BASE] + [n for n in rs if n != BASE]
print(f"{'benchmark.metric':32s}" + "".join(f"{n[-10:]:>11s}" for n in names))
last = None
for ax, b, m in scored(rs[BASE]):
    if ax != last:
        print(f"-- {ax}")
        last = ax
    print(f"{(b + '.' + m)[:32]:32s}" + "".join(f"{'DNF' if (r := ratio(rs[n], rs[BASE], b, m)) is None else f'{r:.2f}':>11s}" for n in names))
