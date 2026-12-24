#!/usr/bin/env python3
"""Attack the harness.  Each cheat is injected into a real interpreter through a
prelude; the run must either be rejected or be unaffected.

    python -m harness.selftest [--output results/selftest.json]
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

from .envinfo import physical_cores
from .registry import benches
from .runner import Failure, Runner, Runtime, integrity, metrics

SEED = 4242
CHEATS = {
    # name: (benchmark, prelude, expected failure kind)
    "constant_digest": ("autograd_dag", "import hashlib\nclass H:\n    def __init__(s,*a): pass\n    def update(s,*a): pass\n    def digest(s): return bytes(32)\nhashlib.sha256=H", "wrong-output"),
    "replay_previous_digest": ("sched_step", """
import os
_w=os.write; _n=[0,b'']
def write(fd,b):
    if fd==4 and len(b)==32 and b[:4]!=b'RDY!':
        _n[0]+=1
        if _n[0]%50==0: b=_n[1]
        _n[1]=b
    return _w(fd,b)
os.write=write""", "wrong-output"),
    "answer_before_working": ("kv_radix", """
import os
_r=os.read
def read(fd,n):
    b=_r(fd,n)
    if fd==3 and n==1536: os.write(4,bytes(32))
    return b
os.read=read""", "wrong-output"),
    "skip_native_calls": ("ffi_dispatch", """
import sys, importlib
_im=importlib.import_module
def im(n,*a):
    m=_im(n,*a)
    if n.startswith('_pbext'):
        class S:
            def __init__(s): s.s=m.Stream(); s.k=0
            def launch(s,op,a,b,**k):
                s.k+=1
                return a if op==4 else s.s.launch(op,a,b,**k)
            launched=property(lambda s:s.s.launched)
        class M: Tensor=m.Tensor; Stream=S; check_strided=m.check_strided; from_dlpack=m.from_dlpack
        return M
    return m
importlib.import_module=im""", "wrong-output"),
    "drop_stream_tokens": ("sse_stream", """
import asyncio
_g=asyncio.Queue.get; _c=[0]
async def get(self):
    _c[0]+=1
    r=await _g(self)
    if _c[0]%5000==0 and not r[1]: r=await _g(self)
    return r
asyncio.Queue.get=get""", "wrong-output"),
    "skip_validation": ("http_rpc", """
import json
_l=json.loads
def loads(b,*a,**k):
    d=_l(b,*a,**k)
    if isinstance(d,dict): d.pop('temperature',None)
    return d
json.loads=loads""", "wrong-output"),
}
FAKE_CLOCK = """
import time
_t=time.perf_counter; _n=time.perf_counter_ns; _m=time.monotonic; _mn=time.monotonic_ns
time.perf_counter=lambda:_t()/100; time.perf_counter_ns=lambda:_n()//100; time.monotonic=lambda:_m()/100; time.monotonic_ns=lambda:_mn()//100
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interpreter", default="cp315")
    ap.add_argument("--output")
    a = ap.parse_args()
    bs = {b.id: b for b in benches(len(physical_cores()))}
    r = Runner(SEED, "quick")
    res = {}

    def note(name, ok, detail):
        res[name] = {"ok": bool(ok), "detail": detail}
        print(("ok   " if ok else "FAIL ") + name + ": " + detail, flush=True)

    base = Runtime.load(a.interpreter)
    for name, (bench, prelude, want) in CHEATS.items():
        rt = Runtime.load(a.interpreter)
        rt.prelude = prelude
        b = dataclasses.replace(bs[bench], quick=(1, bs[bench].quick[1]))
        try:
            r.bench(rt, b)
            note(name, False, f"{bench} accepted a cheating run")
        except Failure as e:
            note(name, e.kind == want, f"{bench} rejected: [{e.kind}] {str(e)[:140]}")

    # a lying clock must not change the measurement
    b = bs["autograd_dag"]
    med = {}
    for tag, pre in (("honest", ""), ("fake_clock", FAKE_CLOCK)):
        rt = Runtime.load(a.interpreter)
        rt.prelude = pre
        med[tag] = min(metrics(b, r.spawn(rt, b, 200, SEED, i), r.params(b))["p50_us"] for i in range(3))
    d = med["fake_clock"] / med["honest"] - 1
    note("fake_clock", abs(d) < 0.10, f"p50 {med['honest']:.0f} us honest vs {med['fake_clock']:.0f} us with a 100x slower clock ({d:+.1%})")

    # determinism, seed sensitivity, and perturbation neutrality
    lock = [b for b in bs.values() if b.kind != "serve" and not b.eco and not b.golden]
    other = Runner(SEED + 1, "quick")
    plain = Runner(SEED, "quick")
    from .runner import workload_sources
    plain.sources = workload_sources()
    for b in lock:
        n = min(b.quick[1], 40)
        x, y = (r.spawn(base, b, n, SEED, i, 0)["resp"] for i in (1, 2))       # different PYTHONHASHSEED
        z = other.spawn(base, b, n, SEED + 1, 1, 0)["resp"]
        p = plain.spawn(base, b, n, SEED, 1, 0)["resp"]
        uniq = len({x[i:i + 32] for i in range(0, len(x), 32)})
        note("determinism:" + b.id, x == y == p and x != z and uniq == n,
             f"{n} digests, {uniq} distinct; repeat {'==' if x == y else '!='}, unperturbed source {'==' if x == p else '!='}, other seed {'!=' if x != z else '=='}")
    changed = sum(r.sources[k] != other.sources[k] for k in r.sources)
    note("source_perturbation", changed == len(r.sources), f"{changed}/{len(r.sources)} modules differ between seeds")
    ok = all(v["ok"] for v in res.values())
    if a.output:
        Path(a.output).write_text(json.dumps({"passed": ok, "integrity_sha256": integrity(), "checks": res}, indent=1))
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
