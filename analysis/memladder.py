#!/usr/bin/env python3
"""Smallest cgroup in which each runtime still completes the churn workload, and
how much slower it gets on the way down.

    python analysis/memladder.py cp315 cp315t pypy graalpy --json results/memory_ladder.json
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.envinfo import physical_cores  # noqa: E402
from harness.registry import benches  # noqa: E402
from harness.runner import Failure, Runner, Runtime, metrics  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("runtimes", nargs="+")
ap.add_argument("--limits", default="0,512,384,320,256,224,192,176,160,144,128,112,96,80")
ap.add_argument("--iters", type=int, default=2500)
ap.add_argument("--seed", type=int, default=20260101)
ap.add_argument("--json")
a = ap.parse_args()
bench = next(b for b in benches(len(physical_cores())) if b.id == "mem_constrained")
r = Runner(a.seed, "quick")
out = {}
for name in a.runtimes:
    rt = Runtime.load(name)
    out[name] = {}
    for lim in map(int, a.limits.split(",")):
        b = dataclasses.replace(bench, memlimit_mb=lim)
        try:
            m = r.spawn(rt, b, a.iters, a.seed, 0, 1)
            if m["resp"] != r.golden(b, a.iters, a.seed):
                raise Failure("wrong-output", "digest mismatch")
            x = metrics(b, m, r.params(b))
            out[name][lim] = {"mean_us": round(x["mean_us"], 1), "p999_us": round(x["p999_us"], 1)}
        except Failure as e:
            out[name][lim] = {"failed": e.kind, "detail": str(e)}
    base = out[name][0]["mean_us"]
    print(f"{name:12s}" + "  ".join(f"{k or 'none'}:{'OOM' if 'failed' in v else '%.2fx' % (v['mean_us'] / base)}" for k, v in out[name].items()), flush=True)
if a.json:
    Path(a.json).write_text(json.dumps({"iters": a.iters, "limits_mb_0_is_unlimited": out}, indent=1))
