"""Hard Gate 0: compatibility & semantic integrity (pass/fail, never scored)."""
import json
import os
import re
import signal
import subprocess
from pathlib import Path

from . import build
from .provision import LIBS, reason

ROOT = build.ROOT
COMPAT = ROOT / "compat"


def run_file(rt, path, args=(), timeout=180):
    """Run one compat file in its own process; a crash is attributed to the test that was running."""
    tmp = ROOT / ".cache/gate"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        p = subprocess.run([rt.python, *rt.args, str(COMPAT / "_t.py"), str(path), *args], capture_output=True, text=True, errors="replace",
                           timeout=timeout, env=rt.environ("0", str(tmp)), cwd=tmp)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, err, rc = (e.stdout or b"").decode(errors="replace"), (e.stderr or b"").decode(errors="replace"), "timeout"
    i = out.rfind("RESULT ")
    if i >= 0:
        return json.loads(out[i + 7:].splitlines()[0])
    ran = re.findall(r"^RUN test_(\w+)", err, re.M)
    why = f"timeout after {timeout}s" if rc == "timeout" else f"killed by {signal.Signals(-rc).name}" if rc < 0 else f"exit {rc}: {reason(err)}"
    return {(ran[-1] if ran else "<import>"): {"tier": "language", "status": "CRASH" if ran else "FAIL", "reason": why.replace(str(Path.home()), "~"),
                                               "note": "remaining tests in this file did not run"}}


def without(rt, path, args, res):
    """After a crash, rerun the file with the crashing test removed so one crash cannot hide other results."""
    skipped = {}
    src = Path(path).read_text()
    for _ in range(5):
        crash = [k for k, v in res.items() if v["status"] == "CRASH"]
        if not crash:
            break
        skipped[crash[0]] = {k: v for k, v in res[crash[0]].items() if k != "note"}
        src += f"\ndel test_{crash[0]}\n"
        f = ROOT / ".cache/gate" / Path(path).name
        f.write_text(src)
        res = run_file(rt, f, args)
    return {**res, **skipped}


def tally(res):
    n = lambda t, ok: sum(1 for v in res.values() if v["tier"] == t and (v["status"] == "PASS") == ok)
    return {"language": {"pass": n("language", True), "fail": n("language", False)}, "impl_detail": {"pass": n("impl_detail", True), "fail": n("impl_detail", False)},
            "failures": {k: v for k, v in res.items() if v["status"] != "PASS"}}


def abi_matrix(rt, ref):
    """native builds with the runtime's own headers, plus binaries built once against CPython headers."""
    cells = {}

    def cell(name, make):
        try:
            d, mod = make()
        except build.BuildError as e:
            cells[name] = {"status": "UNSUPPORTED", "stage": "build", "reason": str(e)[:400]}
            return
        r = without(rt, COMPAT / "abi_tests.py", [f"dir={d}", f"mod={mod}"], run_file(rt, COMPAT / "abi_tests.py", [f"dir={d}", f"mod={mod}"]))
        t = tally(r)
        bad = t["language"]["fail"]
        cells[name] = {"status": "FAIL" if bad else "PASS", **t}
        if "<import>" in r:
            cells[name] = {"status": "UNSUPPORTED", "stage": "load", "reason": r["<import>"]["reason"]}

    cell("source:full", lambda: build.ext(rt.info, "full"))
    stable = build.native_stable_variant(rt.info)
    cell(f"source:{stable}", lambda: build.ext(rt.info, stable))
    if ref:
        cell("binary:abi3(built for CPython 3.12+)", lambda: build.foreign_ext(ref["gil"], rt.info, "abi3"))
        cell("binary:abi3t(built for CPython 3.15+)", lambda: build.foreign_ext(ref["ft"], rt.info, "abi3t"))
    return cells


def libraries(rt):
    out = {}
    for _, mod, _ in LIBS:
        r = run_file(rt, COMPAT / "lib_tests.py", [f"lib={mod}"], timeout=240)
        v = next(iter(r.values()))
        if v["status"] == "PASS":
            out[mod] = {"status": "PASS", **v["info"]}
        else:
            missing = f"No module named '{mod}'" in v["reason"]
            out[mod] = {"status": "UNSUPPORTED" if missing else "FAIL", "reason": v["reason"]}
            for rec in (ROOT / "results").glob("provision.*.json"):      # attach the recorded install failure
                p = json.loads(rec.read_text()).get(Path(rt.python).parent.parent.name, {}).get("libs", {}).get(mod, {})
                if missing and p.get("status") == "UNSUPPORTED":
                    out[mod].update(stage=p["stage"], reason=p["reason"])
    return out


def run_gate(rt, full, required_libs=None):
    sem = {}
    for f in sorted((COMPAT / "semantics").glob("*.py")):
        sem[f.stem] = tally(without(rt, f, (), run_file(rt, f)))
    ref = None
    try:
        from .runner import Runtime
        ref = {"gil": Runtime.load("cp315").info, "ft": Runtime.load("cp315t").info}
    except Exception as e:
        ref_err = str(e)
    abi = abi_matrix(rt, ref)
    libs = libraries(rt) if full else {}
    reasons = [f"semantics:{f}.{k}" for f, t in sem.items() for k, v in t["failures"].items() if v["tier"] == "language"]
    reasons += [f"abi:{k}" for k, v in abi.items() if k.startswith("source:") and v["status"] != "PASS"]
    want = "binary:abi3t" if rt.info["gil_disabled_build"] else "binary:abi3("
    reasons += [f"abi:{k}" for k, v in abi.items() if k.startswith(want) and v["status"] != "PASS"]
    if full:
        need = required_libs if required_libs is not None else [m for _, m, _ in LIBS]
        reasons += [f"lib:{m}" for m in need if libs[m]["status"] != "PASS"]
    return {"passed": not reasons, "blocking": reasons, "scope": "full" if full else "quick (libraries not checked)", "semantics": sem, "abi": abi, "libraries": libs}
