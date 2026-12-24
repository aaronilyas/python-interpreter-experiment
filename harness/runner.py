"""Runs one benchmark process under pbdrv, verifies it and derives metrics."""
import array
import hashlib
import json
import os
import random
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from . import build, genpkg, perturb, stats
from .envinfo import physical_cores

ROOT = build.ROOT
CACHE = ROOT / ".cache"
WORKLOADS = ROOT / "workloads"
FOREIGN_LIMIT = 0.05        # share of the pinned cores used by unrelated processes
QUICK_BUDGET_S = 3.0        # quick mode: stop adding processes to a benchmark after this long


class Unsupported(Exception):
    """The runtime cannot run this workload; str(e) is the exact reason."""


class Failure(Exception):
    """Wrong output, crash, time-out or out-of-memory."""

    def __init__(self, kind, msg):
        super().__init__(msg)
        self.kind = kind


class Runtime:
    def __init__(self, name, python, args=(), env=None, prelude="", family=None, label=None):
        self.name = name
        # keep venv symlinks: resolving them would lose site-packages
        self.python = str(ROOT / python) if not os.path.isabs(python) else python
        self.args, self.env, self.prelude = list(args), dict(env or {}), prelude
        self.family, self.label = family or name, label or name
        if not os.access(self.python, os.X_OK):
            raise Unsupported(f"interpreter not found or not executable: {python}")
        self.info = build.probe([self.python, *self.args], self.environ("0", "/tmp"))

    @classmethod
    def load(cls, spec, args=(), env=None):
        table = json.loads((ROOT / "harness/runtimes.json").read_text())
        if spec in table:
            t = dict(table[spec])
            t["args"] = [*t.get("args", ()), *args]
            t["env"] = {**t.get("env", {}), **(env or {})}
            return cls(spec, **t)
        return cls(Path(spec).name if not args else Path(spec).name + " " + " ".join(args), os.path.abspath(spec), args, env)

    def environ(self, hashseed, home):
        e = {"PATH": "/usr/bin:/bin", "HOME": home, "TMPDIR": home, "LANG": "C.UTF-8", "PYTHONHASHSEED": hashseed, "PYTHONNOUSERSITE": "1"}
        e.update(self.env)
        return e

    def describe(self):
        i = {k: v for k, v in self.info.items() if k not in ("include", "executable")}
        p = os.path.realpath(self.python)
        return {"name": self.name, "label": self.label, "family": self.family, "args": self.args, "env": self.env, "prelude": self.prelude,
                "binary_sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest(), "build": i}


def workload_sources():
    return {p.stem: p.read_text() for p in sorted(WORKLOADS.glob("*.py")) if p.stem != "__init__"}


def integrity():
    """Hash of everything that defines the measurement."""
    files = sorted([*WORKLOADS.rglob("*.py"), *WORKLOADS.rglob("*.c"), *(ROOT / "harness").glob("*.py"), *(ROOT / "compat").rglob("*.py")])
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(ROOT)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def cpu_plan(ncores, smt=True):
    """IUT gets the last `ncores` physical cores (all SMT siblings, so a VM's JIT
    and GC threads have somewhere to run); driver/loadgen get the next core down.
    Thread-scaling runs use smt=False: every thread count sees the same set of one
    logical cpu per core, so T_1 and T_N differ only in the number of threads."""
    cores = physical_cores()
    if ncores > len(cores):
        raise Unsupported(f"needs {ncores} physical cores, machine has {len(cores)}")
    iut = [c for g in cores[len(cores) - ncores:] for c in (g if smt else g[:1])]
    rest = cores[:len(cores) - ncores]
    drv = rest[-1] if rest else [cores[0][-1]]
    return iut, drv


def csv(v):
    return ",".join(map(str, v))


class Runner:
    def __init__(self, seed, mode, log=print, keep=False):
        self.seed, self.mode, self.log, self.keep = seed, mode, log, keep
        self.sources = perturb.perturb_all(workload_sources(), seed)
        self.src_hash = hashlib.sha256(json.dumps(workload_sources(), sort_keys=True).encode()).hexdigest()[:16]
        self.drv, self.lg = build.tool("pbdrv"), build.tool("loadgen")
        self.reference = None      # lazily created trusted runtime for golden digests

    # ---- inputs
    def challenges(self, b, iters, seed):
        return random.Random(f"{seed}:{b.golden or b.id}:challenge").randbytes(b.clen * iters)

    def params(self, b):
        return {**b.cfg, **(b.quick_cfg if self.mode == "quick" else {})}

    # ---- one process
    def spawn(self, rt, b, iters, seed, idx, foreign_retry=2, unlimited=False):
        for attempt in range(foreign_retry + 1):
            m = self._spawn(rt, b, iters, seed, idx, unlimited)
            m["attempt"] = attempt
            if m["foreign_share"] <= FOREIGN_LIMIT:
                break
            if attempt == 0 or m["foreign_share"] < best["foreign_share"]:
                best = m
            if attempt < foreign_retry:
                time.sleep(0.5)
        else:
            m = best
        m["noisy_env"] = m["foreign_share"] > FOREIGN_LIMIT
        return m

    def _spawn(self, rt, b, iters, seed, idx, unlimited):
        CACHE.mkdir(exist_ok=True)
        run = CACHE / "run" / uuid.uuid4().hex[:12]
        src = run / ("m" + uuid.uuid4().hex[:8])
        src.mkdir(parents=True)
        try:
            return self._run_in(run, src, rt, b, iters, seed, idx, unlimited)
        finally:
            if not self.keep:
                shutil.rmtree(run, ignore_errors=True)

    def _run_in(self, run, src, rt, b, iters, seed, idx, unlimited):
        for k, text in self.sources.items():
            (src / f"{k}.py").write_text(text)
        entry = src / "worker.py"
        if rt.prelude:
            entry.write_text(rt.prelude + "\n" + entry.read_text())
        p = self.params(b)
        cfg = {"dir": str(src), "module": b.module, "clen": b.clen, "seed": random.Random(f"{seed}:{b.golden or b.id}").getrandbits(30),
               "tmp": str(run), "pyargs": rt.args, "path": [], **p}
        if b.ext:
            variant = "full" if b.ext == "full" else build.native_stable_variant(rt.info)
            try:
                d, mod = build.ext(rt.info, variant)
            except build.BuildError as e:
                raise Unsupported(f"extension ({variant}) does not build: {e}")
            cfg["ext"] = mod
            cfg["path"].append(str(d))
        if b.kind == "cold":
            pkg = "pk" + hashlib.sha256(str(seed).encode()).hexdigest()[:8]
            cfg["pkg"] = pkg
            cfg["touch"] = genpkg.generate(src, pkg, seed, p["modules"])
        iut, drv = cpu_plan(b.cores, b.smt)
        out = run / "out"
        out.mkdir()
        cmd = [str(self.drv), "--out", str(out), "--cfg", str(run / "cfg.json"), "--cpus", csv(iut), "--drv-cpus", csv(drv),
               "--lg-cpus", csv(drv), "--timeout", str(b.timeout), "--rss-ms", "10"]
        if b.tree:
            cmd.append("--tree")
        if b.kind == "serve":
            cfg["server"] = True
            cfg["vseed"] = cfg["seed"] % 1000003
            if p.get("uds"):
                cfg["uds"] = os.path.join(tempfile.gettempdir(), "pb-" + run.name)   # sun_path is limited to 108 bytes
            addr = "unix:" + cfg["uds"] if p.get("uds") else "tcp:{INFO}"
            lg = b.lg
            cmd += ["--loadgen", f"{self.lg} --mode {lg['mode']} --addr {addr} --conns {lg['conns']} --reqs {iters} --seed {cfg['seed']} "
                    f"--vseed {cfg['vseed']} --max-tokens {lg.get('max_tokens', 1)} --probe-us {lg.get('probe_us', 0)}"]
        else:
            chal = self.challenges(b, iters, seed)
            (run / "chal.bin").write_bytes(chal)
            cmd += ["--chal", str(run / "chal.bin"), "--clen", str(b.clen), "--iters", str(iters), "--mark", str(b.marks)]
        (run / "cfg.json").write_text(json.dumps(cfg))
        cmd += ["--", rt.python, *rt.args, str(entry)]
        limited = b.memlimit_mb and not unlimited
        if limited:
            if not shutil.which("systemd-run"):
                raise Unsupported("systemd-run not available: cannot create a memory-limited cgroup")
            cmd = ["systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", f"MemoryMax={b.memlimit_mb}M", "-p", "MemorySwapMax=0",
                   "-p", "OOMPolicy=continue", *cmd]
        env = rt.environ(str(random.Random(f"{seed}:{idx}").randrange(1, 2**32 - 1)), str(run))
        if limited:
            env.update({k: os.environ[k] for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if k in os.environ})
        if b.kind == "cold" and p["pyc"]:       # prime __pycache__, unmeasured
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if cfg.get("uds"):
            Path(cfg["uds"]).unlink(missing_ok=True)
        if not (out / "meta.json").exists():
            raise Failure("driver", f"driver failed rc={r.returncode}: {r.stderr[-400:]}")
        meta = json.loads((out / "meta.json").read_text())
        err = "\n".join(l for l in r.stderr.splitlines() if l.strip())[-1500:].replace(str(run), "<run>").replace(str(Path.home()), "~")
        lgj = json.loads((out / "loadgen.json").read_text() or "{}") if b.kind == "serve" and (out / "loadgen.json").exists() else None
        if not meta["ok"]:
            last = err.splitlines()[-1] if err else "no stderr"
            if limited and (meta["cg_oom_kill"] > 0 or "MemoryError" in err or "memory" in last.lower()):
                raise Failure("oom", f"does not fit in {b.memlimit_mb} MB (signal {meta['signal']}, after {meta['iters_done']} steps)")
            if meta["timed_out"]:
                raise Failure("timeout", f"exceeded {b.timeout}s after {meta['iters_done']} iterations")
            if lgj and lgj.get("bad"):
                raise Failure("wrong-output", f"load generator rejected {lgj['bad']} responses: {lgj['first_bad']}")
            raise Failure("crash", f"exit={meta['exit_code']} signal={meta['signal']} ready={meta['ready']}: {last}" if err else
                          f"exit={meta['exit_code']} signal={meta['signal']} ready={meta['ready']}")
        lat = array.array("Q", (out / "lat.bin").read_bytes())
        resp = (out / "resp.bin").read_bytes()
        mark = array.array("Q", (out / "mark.bin").read_bytes())
        rss = array.array("Q", (out / "rss.bin").read_bytes())
        wall_ms = meta["region_ns"] / 1e6
        tc = meta["pmu"]["task_clock_ns"].get("region")
        foreign = max(0.0, meta["region_busy_ms"] - tc / 1e6) / (wall_ms * len(iut)) if tc and wall_ms > 200 else 0.0
        return {"meta": meta, "lat": lat, "resp": resp, "mark": mark, "rss": rss, "lg": lgj, "foreign_share": foreign, "stderr": err, "cold": b.kind == "cold"}

    # ---- golden digests
    def golden(self, b, iters, seed):
        if b.kind == "serve":
            return None             # loadgen verifies against its own computation
        p = {k: v for k, v in self.params(b).items() if k not in ("threads", "pyc", "device")}
        key = hashlib.sha256(json.dumps([self.src_hash, b.module, p, b.clen, seed, b.golden or b.id, build.sha(build.EXT_SRC),
                                         build.sha(ROOT / "harness/genpkg.py")], sort_keys=True).encode()).hexdigest()[:24]
        f = CACHE / "golden" / f"{key}.bin"
        have = f.read_bytes() if f.exists() else b""
        if len(have) < 32 * iters:
            if self.reference is None:
                self.reference = Runtime.load("cp315")
            m = self.spawn(self.reference, b, iters, seed, "golden", foreign_retry=0, unlimited=True)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(m["resp"])
            have = m["resp"]
        return have[:32 * iters]

    # ---- one benchmark = several processes
    def bench(self, rt, b):
        procs, iters = getattr(b, self.mode)
        for mod in b.eco:
            r = subprocess.run([rt.python, *rt.args, "-c", f"import {mod}"], capture_output=True, text=True, env=rt.environ("0", str(CACHE)))
            if r.returncode:
                raise Unsupported(f"import {mod}: {(r.stderr.strip().splitlines() or ['killed by signal %d' % -r.returncode])[-1]}")
        rows, summaries = [], []
        t0 = time.monotonic()
        for i in range(procs):
            if self.mode == "quick" and rows and time.monotonic() - t0 > QUICK_BUDGET_S:
                break
            seed = self.seed + (i % 2 if self.mode == "full" else 0)     # full mode covers two input streams
            tg = time.monotonic()
            gold = self.golden(b, iters, seed)
            t0 += time.monotonic() - tg          # computing golden digests is not the runtime's fault
            m = self.spawn(rt, b, iters, seed, i, foreign_retry=1 if self.mode == "quick" else 3)
            if gold is not None and m["resp"] != gold:
                bad = next(k for k in range(iters) if m["resp"][32 * k:32 * k + 32] != gold[32 * k:32 * k + 32])
                raise Failure("wrong-output", f"digest mismatch at iteration {bad} (process {i})")
            rows.append(metrics(b, m, self.params(b)))
            summaries.append(summary(m))
        return aggregate(b, rows, summaries, iters, procs)


def summary(m):
    x, pmu = m["meta"], m["meta"]["pmu"]
    region = "boot" if m.get("cold") else "region"
    g = lambda k: pmu[k].get(region)
    s = {"wall_s": round(x["region_ns"] / 1e9, 4), "user_s": x["user_s"], "sys_s": x["sys_s"], "nvcsw": x["nvcsw"], "nivcsw": x["nivcsw"],
         "vm_hwm_mb": round(x["vm_hwm_kb"] / 1024, 1), "threads": x["threads"], "foreign_share": round(m["foreign_share"], 4),
         "noisy_env": m.get("noisy_env", False), "retries": m.get("attempt", 0)}
    for k in pmu:
        s[k] = pmu[k].get(region, pmu[k].get("error"))
    if g("cycles"):
        s["ipc"] = round(g("instructions") / g("cycles"), 3)
        s["freq_ratio"] = round(g("cycles") / g("ref_cycles"), 3) if g("ref_cycles") else None
    return s


def metrics(b, m, p):
    x = m["meta"]
    out = {"boot_ms": x["ready_ns"] / 1e6, "rss_peak_mb": max(x["vm_hwm_kb"], x["rss_peak_sampled_kb"]) / 1024}
    if x["pmu"]["task_clock_ns"].get("region") and x["region_ns"]:
        out["cpu_util"] = x["pmu"]["task_clock_ns"]["region"] / x["region_ns"]
    if b.kind == "serve":
        lg = m["lg"]
        out.update(rate_steady=lg["rate_steady"], rate_total=lg["rate_total"], probe_p50_us=lg["probe_us"]["p50"], probe_p99_us=lg["probe_us"]["p99"])
        for k in ("ttft", "itl", "lat"):
            if k + "_us" in lg:
                for q in ("p50", "p95", "p99", "p999", "max"):
                    out[f"{k}_{q}_us"] = lg[k + "_us"][q]
        if lg.get("events") and b.lg["mode"] == "sse":
            out["clumped_frac"] = lg["clumped_frac"]
        return out
    lat = [v / 1e3 for v in m["lat"]]
    if b.kind == "cold":
        out["boot_ms"] += lat[0] / 1e3      # READY could be sent early; the digest could not
        return out
    first = lat[0]
    steady = lat[max(b.marks, int(len(lat) * b.warm)):]
    s = sorted(steady)
    out.update(mean_us=sum(steady) / len(steady), p50_us=stats.quantile(s, .5), p95_us=stats.quantile(s, .95), p99_us=stats.quantile(s, .99),
               p999_us=stats.quantile(s, .999), max_us=s[-1], first_us=first,
               # mean of the slowest 1%: frequency x severity of pauses; p99.9 alone cannot see frequency
               tail1pct_us=(lambda w: sum(w) / len(w))(s[-max(1, len(s) // 100):]))
    if b.module == "parallel":
        out["docs_per_s"] = p["docs"] * 1e6 / out["mean_us"]
    if b.calls:
        out["ns_per_call"] = out["mean_us"] * 1e3 / b.calls
    if b.id == "warmup_curve":
        out["first5_us"] = sum(lat[:5]) / 5
        out["cum100_ms"] = sum(lat[:100]) / 1e3
        for k in (1, 5, 25, 100, 1000):
            if k <= len(lat):
                w = lat[max(0, k - max(1, k // 10)):k]          # trailing window, 10% of k
                out[f"iter{k}_us"] = sum(w) / len(w)
        total = sum(lat)
        out["cum_total_ms"] = total / 1e3
        final = stats.median(lat[-max(5, len(lat) // 10):])
        out["iters_to_steady"] = next((i + 1 for i in range(len(lat)) if stats.median(lat[i:i + 5]) <= final * 1.10), len(lat))
    if b.module == "memchurn":
        half = [v for t, v in zip(m["rss"][::2], m["rss"][1::2]) if t > x["ready_ns"] + x["region_ns"] / 2 and v]
        out["rss_steady_mb"] = (stats.median(half) if half else x["rss_end_kb"]) / 1024
        out["bytes_per_live"] = max(1.0, (m["mark"][0] - x["rss_ready_kb"]) * 1024 / p["live"])
    return out


def derive(results):
    """Metrics that need two benchmarks: scaling efficiency and constrained-memory slowdown."""
    def rel(name, num, den, key, scale=1.0, floor=0.0):
        x, y = results.get(num), results.get(den)
        if not x or not y or x["status"] != "OK" or y["status"] != "OK":
            return
        a, b = x["metrics"]["mean_us"], y["metrics"]["mean_us"]
        v = [max(floor, p / q / scale) for p, q in zip(a["values"], b["values"])]
        results[name]["metrics"][key] = {"median": max(floor, a["median"] / b["median"] / scale), "ci95": stats.bootstrap_ci(v),
                                         "cv": round(stats.cv(v), 4) if len(v) > 1 else None, "values": [round(z, 4) for z in v]}
    for k in list(results):
        if k.startswith("par_"):
            stem, t = k.rsplit("_t", 1)
            rel(k, f"{stem}_t1", k, "efficiency", int(t))      # T_1 / (N * T_N)
    # clamped at 1: a limit cannot earn credit.  mem_churn.mean_us is a guard metric, so slowing the
    # unconstrained run down to improve this ratio trips the metric floor.
    rel("mem_constrained", "mem_constrained", "mem_churn", "slowdown", floor=1.0)


def aggregate(b, rows, summaries, iters, planned):
    ms = {}
    for k in rows[0]:
        v = [r[k] for r in rows if r.get(k) is not None]
        ms[k] = {"median": stats.median(v), "ci95": stats.bootstrap_ci(v), "cv": round(stats.cv(v), 4) if len(v) > 1 else None, "values": [round(x, 4) for x in v]}
    noisy = [k for k in b.scored if k in ms and (ms[k]["cv"] or 0) > 0.05]
    return {"status": "OK", "axis": b.axis, "scored": list(b.scored), "guard": list(b.guard), "primary": b.primary, "eco": bool(b.eco), "procs": len(rows), "procs_planned": planned, "iters": iters,
            "verified": "loadgen" if b.kind == "serve" else "golden-digest", "noisy": noisy, "noisy_env_procs": sum(s["noisy_env"] for s in summaries),
            "metrics": ms, "processes": summaries}
