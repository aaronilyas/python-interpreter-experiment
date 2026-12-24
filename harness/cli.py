import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from .envinfo import manifest, physical_cores
from .gate import run_gate
from .registry import AXES, HIGHER, benches
from .runner import Failure, Runner, Runtime, Unsupported, derive, integrity

SCHEMA = 1


def parse():
    p = argparse.ArgumentParser(description="Benchmark one Python interpreter on six competing DL/serving axes plus a compatibility gate.")
    p.add_argument("--interpreter", required=True, help="path to a python binary, or a name from harness/runtimes.json")
    p.add_argument("--iarg", action="append", default=[], help="extra interpreter argument (repeatable), e.g. --iarg=-X --iarg=gil=1")
    p.add_argument("--ienv", action="append", default=[], metavar="K=V", help="extra environment variable for the interpreter (repeatable)")
    p.add_argument("--suite", default="all", help="all, or comma-separated axes: " + ", ".join(AXES))
    p.add_argument("--bench", help="comma-separated benchmark ids (overrides --suite)")
    p.add_argument("--mode", choices=("quick", "full"), default="quick")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", default="20260101", help="integer, or 'random' for an unpredictable input stream")
    p.add_argument("--eco", action=argparse.BooleanOptionalAction, help="real-library workloads (default: full mode only)")
    p.add_argument("--gate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gate-only", action="store_true")
    p.add_argument("--strict", action="store_true", help="exit 1 without measuring when the gate fails")
    p.add_argument("--procs", type=int, help="override the number of processes per benchmark (exploration only)")
    p.add_argument("--keep", action="store_true", help="keep .cache/run/* directories")
    return p.parse_args()


def main():
    a = parse()
    seed = random.SystemRandom().getrandbits(31) if a.seed == "random" else int(a.seed)
    log = lambda *x: print(*x, file=sys.stderr, flush=True)
    t0 = time.time()
    try:
        rt = Runtime.load(a.interpreter, a.iarg, dict(e.split("=", 1) for e in a.ienv))
    except (Unsupported, Exception) as e:
        log(f"cannot use {a.interpreter}: {e}")
        return 2
    eco = a.eco if a.eco is not None else a.mode == "full"
    if a.suite != "all" and set(a.suite.split(",")) - set(AXES):
        log("unknown axis; choose from", ", ".join(AXES))
        return 2
    sel = []
    for b in benches(len(physical_cores())):
        if a.bench:
            if b.id in a.bench.split(","):
                sel.append(b)
        elif (a.suite == "all" or b.axis in a.suite.split(",")) and (eco or not b.eco) and not (b.full_only and a.mode == "quick"):
            sel.append(b)
    if a.bench and len(sel) != len(set(a.bench.split(","))):
        log("unknown benchmark id; known:", ", ".join(b.id for b in benches(len(physical_cores()))))
        return 2
    res = {"schema": SCHEMA, "mode": a.mode, "seed": seed, "integrity_sha256": integrity(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "load_avg_start": os.getloadavg(), "runtime": rt.describe(), "env": manifest(), "gate": None, "benchmarks": {}}
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        res["elapsed_s"] = round(time.time() - t0, 1)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1))
        tmp.replace(out)

    if a.gate:
        g = res["gate"] = run_gate(rt, a.mode == "full" or a.gate_only)
        log(f"gate: {'PASS' if g['passed'] else 'FAIL ' + ', '.join(g['blocking'])}  [{time.time() - t0:.0f}s]")
        save()
        if a.gate_only or (a.strict and not g["passed"]):
            return 0 if g["passed"] else 1
    r = Runner(seed, a.mode, keep=a.keep)
    if a.procs:
        res["procs_override"] = a.procs
        for b in sel:
            setattr(b, a.mode, (a.procs, getattr(b, a.mode)[1]))
    wrong = []
    for b in sel:
        t = time.time()
        try:
            m = r.bench(rt, b)
            txt = "  ".join(f"{k}={m['metrics'][k]['median']:.1f}{'' if (m['metrics'][k]['cv'] or 0) <= .05 else ' (CV %.0f%%)' % (100 * m['metrics'][k]['cv'])}"
                            for k in (b.scored or (b.primary,)) if k in m['metrics'])
        except Unsupported as e:
            m, txt = {"status": "UNSUPPORTED", "reason": str(e)}, f"UNSUPPORTED {e}"
        except Failure as e:
            m, txt = {"status": "FAILED", "kind": e.kind, "reason": str(e)}, f"FAILED[{e.kind}] {e}"
            if e.kind not in ("oom",):
                wrong.append(f"{b.id}:{e.kind}")
        m.setdefault("axis", b.axis)
        m.setdefault("eco", bool(b.eco))
        m["wall_s"] = round(time.time() - t, 1)
        res["benchmarks"][b.id] = m
        log(f"{b.axis:15s} {b.id:22s} {txt}  [{m['wall_s']}s]")
        save()
    derive(res["benchmarks"])
    if res["gate"] is not None and wrong:           # wrong output or a crash is a compatibility failure
        res["gate"]["passed"] = False
        res["gate"]["blocking"] += [f"workload:{w}" for w in wrong]
    res["integrity_ok"] = integrity() == res["integrity_sha256"]     # nobody edited the harness mid-run
    res["load_avg_end"] = os.getloadavg()
    save()
    log(f"done in {res['elapsed_s']}s -> {out}")
    return 0 if not res["gate"] or res["gate"]["passed"] else 1
